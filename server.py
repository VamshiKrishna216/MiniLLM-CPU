"""Serve MiniLLM-CPU through local Ollama and OpenAI HTTP endpoints."""
import argparse
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
import torch
import uvicorn

from minillm import ROOT, load
from model import GPT
from sentence_guide import SentenceGuide

MODEL = "minillm-cpu"
MODEL_TAG = MODEL + ":latest"
WEIGHTS = ROOT / "artifacts" / "model.pt"
Prompt = Annotated[str, Field(max_length=65536)]
TokenLimit = Annotated[int, Field(ge=1, le=4096)]
Temperature = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Seed = Annotated[int, Field(ge=-(2**63), le=2**64 - 1)]
Stop = Annotated[str, Field(min_length=1, max_length=128)]
Stops = Annotated[list[Stop], Field(max_length=8)]


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: Prompt


class OllamaOptions(BaseModel):
    temperature: Temperature = 0.8
    num_predict: TokenLimit | Literal[-1] = 160
    seed: Seed | None = None
    stop: Stops = Field(default_factory=list)


class OllamaRequest(BaseModel):
    model: str
    stream: bool = True
    options: OllamaOptions | None = None


class OllamaGenerate(OllamaRequest):
    prompt: Prompt = ""
    system: Prompt = ""


class OllamaChat(OllamaRequest):
    messages: Annotated[list[Message], Field(max_length=128)]


class OpenAIRequest(BaseModel):
    model: str
    stream: bool = False
    temperature: Temperature = 0.8
    max_tokens: TokenLimit | None = None
    max_completion_tokens: TokenLimit | None = None
    seed: Seed | None = None
    stop: Stop | Stops | None = None
    n: Literal[1] = 1


class OpenAICompletion(OpenAIRequest):
    prompt: Prompt


class OpenAIChat(OpenAIRequest):
    messages: Annotated[list[Message], Field(min_length=1, max_length=128)]


def chat_prompt(messages):
    return "\n".join(f"{message.role.title()}: {message.content}" for message in messages) + "\nAssistant:"


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Generation:
    def __init__(self, model, lock, prompt, count, temperature, seed, stops, guide=None):
        self.tokens = iter(model.iter_generate(prompt, count, temperature, seed, guide))
        self.lock = lock
        self.stop_sequences = stops
        self.start = time.perf_counter_ns()
        self.eval_duration = 0
        self.eval_count = 0
        self.prompt_count = max(1, min(len(prompt), GPT.context))
        self.reason = "length"

    def __iter__(self):
        pending = ""
        while True:
            with self.lock:
                started = time.perf_counter_ns()
                char = next(self.tokens, None)
                self.eval_duration += time.perf_counter_ns() - started
            if char is None:
                break
            self.eval_count += 1
            pending += char
            matched = max((stop for stop in self.stop_sequences if pending.endswith(stop)),
                          key=len, default="")
            if matched:
                yield from pending[:-len(matched)]
                self.reason = "stop"
                return
            while pending and not any(stop.startswith(pending) for stop in self.stop_sequences):
                yield pending[0]
                pending = pending[1:]
        yield from pending

    def usage(self):
        return {"prompt_tokens": self.prompt_count, "completion_tokens": self.eval_count,
                "total_tokens": self.prompt_count + self.eval_count}


def create_app(weights=WEIGHTS, threads=2, sentence_guide=False):
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(min(threads, os.cpu_count() or 1))
        state = load(weights)
        model = GPT().eval()
        model.load_state_dict(state["model"])
        app.state.model = model
        app.state.guide = SentenceGuide() if sentence_guide else None
        stat = weights.stat()
        app.state.listing = {
            "name": MODEL_TAG, "model": MODEL_TAG,
            "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "size": stat.st_size, "digest": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "details": {"format": "pytorch", "family": MODEL, "families": [MODEL],
                        "parameter_size": "953.7K", "quantization_level": "F32"},
        }
        app.state.created = int(stat.st_mtime)
        yield

    app = FastAPI(title="MiniLLM-CPU", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        message = exc.detail
        error = {"message": message, "type": "invalid_request_error", "code": "model_not_found"}
        return JSONResponse({"error": error if request.url.path.startswith("/v1/") else message},
                            status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        message = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                            for error in exc.errors())
        error = {"message": message, "type": "invalid_request_error"}
        return JSONResponse({"error": error if request.url.path.startswith("/v1/") else message},
                            status_code=400)

    def check_model(model):
        if model not in (MODEL, MODEL_TAG):
            raise HTTPException(404, f"Model {model!r} is unavailable. Use {MODEL_TAG}.")

    @app.head("/", response_class=PlainTextResponse, include_in_schema=False)
    @app.get("/", response_class=PlainTextResponse)
    def health():
        return "MiniLLM-CPU is running"

    @app.get("/api/tags")
    def ollama_models():
        return {"models": [app.state.listing]}

    @app.get("/api/version")
    def version():
        return {"version": "0.1.0"}

    @app.post("/api/show")
    def ollama_model_info(request: OllamaRequest):
        check_model(request.model)
        return {
            "details": app.state.listing["details"], "capabilities": ["completion"],
            "model_info": {"general.architecture": MODEL, f"{MODEL}.context_length": GPT.context},
        }

    def openai_model():
        return {"id": MODEL, "object": "model", "created": app.state.created,
                "owned_by": "local"}

    @app.get("/v1/models")
    def openai_models():
        return {"object": "list", "data": [openai_model()]}

    @app.get("/v1/models/{model}")
    def openai_model_info(model: str):
        check_model(model)
        return {**openai_model(), "id": model}

    def ollama_response(request, prompt, chat):
        check_model(request.model)
        options = request.options or OllamaOptions()
        count = 4096 if options.num_predict == -1 else options.num_predict
        generation = Generation(app.state.model, lock, prompt, count, options.temperature,
                                options.seed, options.stop, app.state.guide)

        def payload(text, done):
            result = {"model": request.model, "created_at": timestamp(), "done": done}
            if chat:
                result["message"] = {"role": "assistant", "content": text}
            else:
                result["response"] = text
            if done:
                result.update(
                    done_reason=generation.reason, total_duration=time.perf_counter_ns() - generation.start,
                    load_duration=0, prompt_eval_count=generation.prompt_count,
                    eval_count=generation.eval_count, eval_duration=generation.eval_duration,
                )
            return result

        if not request.stream:
            return payload("".join(generation), True)

        def events():
            for text in generation:
                yield json.dumps(payload(text, False)) + "\n"
            yield json.dumps(payload("", True)) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/api/generate")
    def ollama_generate(request: OllamaGenerate):
        prompt = request.system + "\n" + request.prompt if request.system else request.prompt
        return ollama_response(request, prompt, False)

    @app.post("/api/chat")
    def ollama_chat(request: OllamaChat):
        return ollama_response(request, chat_prompt(request.messages), True)

    def openai_response(request, prompt, chat):
        check_model(request.model)
        stops = [request.stop] if isinstance(request.stop, str) else request.stop or []
        count = request.max_completion_tokens or request.max_tokens or 160
        generation = Generation(app.state.model, lock, prompt, count, request.temperature,
                                request.seed, stops, app.state.guide)
        kind = "chat.completion" if chat else "text_completion"
        base = {"id": ("chatcmpl-" if chat else "cmpl-") + uuid4().hex,
                "object": kind, "created": int(time.time()), "model": request.model}

        if not request.stream:
            text = "".join(generation)
            choice = {"index": 0, "logprobs": None, "finish_reason": generation.reason}
            if chat:
                choice["message"] = {"role": "assistant", "content": text}
            else:
                choice["text"] = text
            return {**base, "choices": [choice], "usage": generation.usage()}

        def event(text="", role=False, finish=None):
            choice = {"index": 0, "logprobs": None, "finish_reason": finish}
            if chat:
                choice["delta"] = {"role": "assistant", "content": ""} if role else (
                    {} if finish else {"content": text}
                )
            else:
                choice["text"] = text
            item = {**base, "object": "chat.completion.chunk" if chat else kind, "choices": [choice]}
            return "data: " + json.dumps(item) + "\n\n"

        def events():
            if chat:
                yield event(role=True)
            for text in generation:
                yield event(text)
            yield event(finish=generation.reason)
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.post("/v1/completions")
    def openai_completion(request: OpenAICompletion):
        return openai_response(request, request.prompt, False)

    @app.post("/v1/chat/completions")
    def openai_chat(request: OpenAIChat):
        return openai_response(request, chat_prompt(request.messages), True)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--sentence-guide", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.threads < 1:
        parser.error("--port must be 1-65535 and --threads must be positive")
    if not args.weights.is_file():
        parser.error(f"weights file not found: {args.weights}")
    torch.set_num_interop_threads(1)
    uvicorn.run(create_app(args.weights, args.threads, args.sentence_guide),
                host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
