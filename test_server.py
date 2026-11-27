"""Exercise the Windows launcher over real HTTP and measure server inference."""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = "minillm-cpu"


class ProcessMemory(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]


def working_set(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory),
                                          wintypes.DWORD)
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x0410, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        memory = ProcessMemory()
        memory.cb = ctypes.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        mib = 1024 ** 2
        return memory.working_set / mib, memory.peak_working_set / mib
    finally:
        kernel.CloseHandle(handle)


def request(base, path, data=None):
    body = None if data is None else json.dumps(data).encode("utf-8")
    return urlopen(Request(base + path, body, {"Content-Type": "application/json"}), timeout=30)


@contextmanager
def launched(threads, guide, weights):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        command = ["cmd.exe", "/d", "/c", "start_server.bat", "--port", str(port),
                   "--threads", str(threads), "--weights", str(weights)]
        if guide:
            command.append("--sentence-guide")
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log)
        try:
            for _ in range(450):
                if process.poll() is not None:
                    break
                try:
                    with request(base, "/api/tags") as response:
                        ready = bool(json.load(response)["models"])
                except URLError:
                    ready = False
                if ready:
                    log.seek(0)
                    match = re.search(rb"Started server process \[(\d+)\]", log.read())
                    if match:
                        yield base, int(match[1])
                        return
                time.sleep(0.1)
            log.seek(0)
            raise RuntimeError(log.read().decode("utf-8", errors="replace"))
        finally:
            if process.poll() is None:
                subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            process.wait(timeout=10)


class APITests(unittest.TestCase):
    def get(self, path, body=None):
        with request(self.base, path, body) as response:
            return json.load(response)

    def test_listing_and_metadata(self):
        model = self.get("/api/tags")["models"][0]
        self.assertEqual(model["name"], MODEL + ":latest")
        self.assertEqual(model["size"], self.weights.stat().st_size)
        self.assertEqual(self.get("/api/show", {"model": MODEL})["capabilities"], ["completion"])
        self.assertEqual(self.get("/v1/models")["data"][0]["id"], MODEL)
        self.assertEqual(self.get("/v1/models/" + MODEL)["id"], MODEL)
        ollama = shutil.which("ollama")
        if ollama:
            env = {**os.environ, "OLLAMA_HOST": self.base}
            output = subprocess.check_output([ollama, "list"], env=env,
                                             encoding="utf-8", timeout=15)
            self.assertIn(MODEL + ":latest", output)
            completion = subprocess.check_output([ollama, "run", MODEL, "Alice said"],
                                                 env=env, encoding="utf-8", timeout=15,
                                                 stderr=subprocess.PIPE)
            self.assertTrue(completion.strip())

    def test_ollama_stream_matches_batch_and_sample(self):
        body = {"model": MODEL, "prompt": "Alice said", "stream": False,
                "options": {"temperature": 0.8, "seed": 42, "num_predict": 24}}
        result = self.get("/api/generate", body)
        self.assertEqual(result["eval_count"], 24)
        self.assertEqual(result["done_reason"], "length")
        original = "--'\n\n'It's take without,"
        if self.guide:
            self.assertNotEqual(result["response"], original)
        elif self.weights == ROOT / "artifacts" / "model.pt":
            self.assertEqual(result["response"], original)
        body["stream"] = True
        with request(self.base, "/api/generate", body) as response:
            self.assertEqual(response.headers.get_content_type(), "application/x-ndjson")
            frames = [json.loads(line) for line in response]
        self.assertTrue(frames[-1]["done"])
        self.assertEqual("".join(frame["response"] for frame in frames), result["response"])
        if self.guide or self.weights != ROOT / "artifacts" / "model.pt":
            body["options"]["stop"] = [result["response"][:3]]
            body["stream"] = False
            stopped = self.get("/api/generate", body)
            self.assertEqual((stopped["response"], stopped["done_reason"]), ("", "stop"))
            return
        body["options"]["stop"] = ["\n\n"]
        body["stream"] = False
        stopped = self.get("/api/generate", body)
        self.assertEqual(stopped["response"], "--'")
        self.assertEqual(stopped["done_reason"], "stop")
        body["options"]["stop"] = ["--'\n\nx", "-'\n"]
        self.assertEqual(self.get("/api/generate", body)["response"], "-")

    def test_chat_and_openai_sse(self):
        messages = [{"role": "user", "content": "Tell me a story."}]
        chat = self.get("/api/chat", {"model": MODEL, "messages": messages, "stream": False,
                                      "options": {"num_predict": 12, "temperature": 0}})
        base = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 12}
        with request(self.base, "/api/chat", {"model": MODEL, "messages": messages,
                                             "options": {"num_predict": 12, "temperature": 0}}) as response:
            frames = [json.loads(line) for line in response]
        self.assertTrue(frames[-1]["done"])
        self.assertEqual("".join(frame["message"]["content"] for frame in frames),
                         chat["message"]["content"])
        completion = self.get("/v1/chat/completions", base)
        self.assertEqual(completion["choices"][0]["message"], chat["message"])
        self.assertEqual(completion["usage"]["completion_tokens"], 12)
        with request(self.base, "/v1/chat/completions", {**base, "stream": True}) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            lines = [line.decode().strip() for line in response if line.strip()]
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(line.removeprefix("data: "))["choices"][0] for line in lines[:-1]]
        self.assertEqual(chunks[0]["delta"]["role"], "assistant")
        self.assertEqual(chunks[-1]["finish_reason"], "length")
        text = "".join(chunk["delta"].get("content", "") for chunk in chunks)
        self.assertEqual(text, chat["message"]["content"])

    def test_openai_completion_and_errors(self):
        payload = {"model": MODEL, "prompt": "Alice", "temperature": 0, "max_tokens": 10}
        result = self.get("/v1/completions", payload)
        self.assertEqual(len(result["choices"][0]["text"]), 10)
        self.assertEqual(result["usage"]["prompt_tokens"], 5)
        with request(self.base, "/v1/completions", {**payload, "stream": True}) as response:
            frames = [line.decode().strip() for line in response if line.strip()]
        self.assertEqual(frames[-1], "data: [DONE]")
        choices = [json.loads(line.removeprefix("data: "))["choices"][0] for line in frames[:-1]]
        self.assertEqual("".join(choice["text"] for choice in choices), result["choices"][0]["text"])
        with self.assertRaises(HTTPError) as error:
            self.get("/v1/completions", {**payload, "model": "missing"})
        with error.exception as response:
            self.assertEqual(response.code, 404)
            self.assertEqual(json.load(response)["error"]["code"], "model_not_found")
        with self.assertRaises(HTTPError) as error:
            self.get("/api/generate", {"model": MODEL, "options": {"temperature": float("nan")}})
        with error.exception as response:
            self.assertEqual(response.code, 400)
            self.assertIn("temperature", json.load(response)["error"])


def benchmark(base, pid, threads, idle):
    prompt = "Alice said"
    def generate(count):
        body = {"model": MODEL, "prompt": prompt,
                "options": {"num_predict": count, "temperature": 0.8, "seed": 42}}
        start = time.perf_counter()
        with request(base, "/api/generate", body) as response:
            first = json.loads(next(response))
            latency = time.perf_counter() - start
            assert first["response"] and not first["done"]
            for line in response:
                final = json.loads(line)
        assert final["done"] and final["eval_count"] == count
        return latency, time.perf_counter() - start

    generate(32)
    samples = [generate(192) for _ in range(3)]
    active, peak = working_set(pid)
    return {
        "threads": threads, "prompt": prompt, "generated_characters_per_request": 192,
        "requests": len(samples), "warmup_characters": 32,
        "median_http_characters_per_second": statistics.median(192 / elapsed for _, elapsed in samples),
        "median_time_to_first_character_ms": 1000 * statistics.median(first for first, _ in samples),
        "working_set_idle_mib": idle, "working_set_after_requests_mib": active,
        "peak_working_set_mib": peak,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--sentence-guide", action="store_true")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "model.pt")
    args = parser.parse_args()
    weights = args.weights.resolve()
    with launched(args.threads, args.sentence_guide, weights) as (base, pid):
        idle, _ = working_set(pid)
        if args.benchmark:
            results = benchmark(base, pid, args.threads, idle)
            report = json.dumps(results, indent=2) + "\n"
            args.benchmark.write_text(report, encoding="utf-8")
            print(report, flush=True)
        APITests.base = base
        APITests.guide = args.sentence_guide
        APITests.weights = weights
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(APITests)
        result = unittest.TextTestRunner(verbosity=2).run(tests)
    raise SystemExit(not result.wasSuccessful())


if __name__ == "__main__":
    main()
