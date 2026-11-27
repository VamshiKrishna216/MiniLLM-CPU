"""CPU training, benchmarking, and text generation entry points."""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import time

import torch
from torch.nn import functional as F

from model import Characters, GPT

ROOT = Path(__file__).resolve().parent


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def temperature(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("temperature must be finite and nonnegative")
    return number


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def batch(data, size, offsets, rng):
    starts = torch.randint(len(data) - GPT.context, (size,), generator=rng)
    window = data[starts[:, None] + offsets].long()
    return window[:, :-1], window[:, 1:]


def loss_for(model, data, size, offsets, rng):
    x, y = batch(data, size, offsets, rng)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["alphabet"] != Characters.alphabet or state["format"] != 1:
        raise SystemExit("Unsupported model or tokenizer format.")
    return state


def train(args):
    checkpoint = args.run / "checkpoint.pt"
    pause_file = args.run / "pause"
    if args.resume != checkpoint.is_file():
        raise SystemExit("Use --resume with an existing run or choose a new --run directory.")
    raw = args.data.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    tokens = torch.tensor(Characters().encode(text), dtype=torch.uint8)
    split = len(tokens) * 9 // 10
    training, validation = tokens[:split], tokens[split:]
    if min(len(training), len(validation)) <= GPT.context:
        raise SystemExit("Both dataset splits must exceed 128 characters.")

    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = GPT()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    step, history = 0, []
    settings = {"batch_size": args.batch_size, "seed": args.seed, "sha256": digest}
    if args.resume:
        saved = load(checkpoint)
        if saved["settings"] != settings:
            raise SystemExit("Resume requires the same corpus, seed, and batch size.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.set_state(saved["batch_rng"])
        step, history = saved["step"], saved["history"]
        if args.steps < step:
            raise SystemExit("--steps is the total target and must be at least the saved step.")

    artifact = {"format": 1, "alphabet": Characters.alphabet}
    pause = False

    def request_pause(signum, frame):
        nonlocal pause
        pause = True

    signal.signal(signal.SIGINT, request_pause)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, request_pause)
    offsets = torch.arange(GPT.context + 1)
    parameters = sum(t.numel() for t in model.parameters())
    print(f"{parameters:,} parameters | {torch.get_num_threads()} CPU threads | "
          f"{len(training):,} train / {len(validation):,} validation characters", flush=True)

    def record(train_loss):
        eval_rng = torch.Generator().manual_seed(args.seed + 1)
        with torch.inference_mode():
            val_loss = sum(loss_for(model, validation, args.batch_size, offsets, eval_rng).item()
                           for _ in range(8)) / 8
        history.append({"step": step, "train_loss": train_loss, "validation_loss": val_loss})
        return val_loss

    def save():
        atomic_save({**artifact, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "batch_rng": rng.get_state(), "step": step, "settings": settings,
                     "history": history}, checkpoint)
        log = args.run / "loss.csv"
        temporary = log.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, ["step", "train_loss", "validation_loss"])
            writer.writeheader()
            writer.writerows(history)
        os.replace(temporary, log)

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, training, args.batch_size, offsets, rng)
        if not torch.isfinite(loss):
            raise SystemExit("Non-finite training loss. Restart from the last saved checkpoint.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    if args.benchmark:
        for _ in range(args.warmup):
            if pause:
                break
            update()
    else:
        if not history:
            record(None)
        save()
    starting_step = step
    seconds = 0.0
    recent_losses = []
    while step < args.steps and not pause:
        start = time.perf_counter()
        loss = update()
        step += 1
        seconds += time.perf_counter() - start
        if args.benchmark:
            continue
        recent_losses.append(loss)
        if pause_file.is_file():
            pause_file.unlink(missing_ok=True)
            pause = True
        report = step % args.log_every == 0 or step == args.steps or pause
        if report:
            mean_loss = sum(recent_losses) / len(recent_losses)
            recent_losses.clear()
            val = record(mean_loss)
            eta = timedelta(seconds=round(seconds / (step - starting_step) * (args.steps - step)))
            print(f"{step}/{args.steps} | train {mean_loss:.3f} | validation {val:.3f} | "
                  f"ETA {eta}", flush=True)
        if step % args.save_every == 0:
            save()

    if args.benchmark:
        if pause:
            print("Benchmark interrupted.")
            return
        result = {
            "platform": platform.platform(), "processor": platform.processor(),
            "torch": str(torch.__version__), "threads": torch.get_num_threads(),
            "parameters": parameters, "batch_size": args.batch_size, "context": GPT.context,
            "warmup_steps": args.warmup, "measured_steps": step, "seconds": seconds,
            "steps_per_second": step / seconds,
            "tokens_per_second": step * args.batch_size * GPT.context / seconds,
        }
        args.benchmark.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    if not history or history[-1]["step"] != step:
        record(sum(recent_losses) / len(recent_losses) if recent_losses else None)
    save()
    if step == args.steps:
        atomic_save({**artifact, "model": model.state_dict(), "step": step, "sha256": digest,
                     "validation_loss": history[-1]["validation_loss"]}, args.output)
        print(f"Training complete. Weights saved to {args.output}", flush=True)
    else:
        print(f"Paused after step {step}. Resume from {checkpoint}.", flush=True)


def generate(args):
    from sentence_guide import SentenceGuide

    model = GPT()
    model.load_state_dict(load(args.weights)["model"])
    guide = SentenceGuide() if args.sentence_guide else None
    print(model.generate(args.prompt, args.tokens, args.temperature, args.seed, guide))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--steps", type=positive, default=2500)
    training.add_argument("--batch-size", type=positive, default=8)
    training.add_argument("--threads", type=positive, default=2)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    training.add_argument("--data", type=Path, default=ROOT / "data" / "alice.txt")
    training.add_argument("--output", type=Path, default=ROOT / "artifacts" / "model.pt")
    training.add_argument("--log-every", type=positive, default=100)
    training.add_argument("--save-every", type=positive, default=100)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--benchmark", type=Path)
    training.add_argument("--warmup", type=positive, default=5)
    generation = commands.add_parser("generate")
    generation.add_argument("prompt", nargs="?", default="Alice ")
    generation.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "model.pt")
    generation.add_argument("--tokens", type=positive, default=160)
    generation.add_argument("--temperature", type=temperature, default=0.8)
    generation.add_argument("--threads", type=positive, default=2)
    generation.add_argument("--seed", type=int)
    generation.add_argument("--sentence-guide", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(args.threads, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    if args.command == "train":
        if args.benchmark and args.resume:
            parser.error("--benchmark and --resume are mutually exclusive")
        train(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
