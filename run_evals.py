#!/usr/bin/env python3
"""Run the four NormaCAT-QA evals in parallel and print accuracy."""

import concurrent.futures as futures
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK = "normacatqa"
LOG_DIR = ROOT / "llm/evals/run_all_logs"


def lm_eval() -> list[str]:
    if os.environ.get("LM_EVAL_BIN"):
        return shlex.split(os.environ["LM_EVAL_BIN"])
    return [sys.executable, "-m", "lm_eval"]


def chat_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


def openai_args(model: str, base_url: str | None = None) -> str:
    parts = [f"model={model}"]
    if base_url:
        parts.append(f"base_url={chat_url(base_url)}")
    parts += [
        f"num_concurrent={os.environ.get('NUM_CONCURRENT', '2')}",
        f"max_retries={os.environ.get('MAX_RETRIES', '3')}",
        "tokenized_requests=False",
        f"max_gen_toks={os.environ.get('MAX_GEN_TOKS', '2048')}",
    ]
    return ",".join(parts)


def litellm_model(model: str) -> str:
    return model if "/" in model else f"gemini/{model}"


def litellm_args(model: str) -> str:
    return ",".join(
        [
            f"model={litellm_model(model)}",
            f"num_concurrent={os.environ.get('NUM_CONCURRENT', '2')}",
            f"max_retries={os.environ.get('MAX_RETRIES', '3')}",
            "tokenized_requests=False",
            f"max_gen_toks={os.environ.get('MAX_GEN_TOKS', '2048')}",
        ]
    )


def model_arg(args: str, key: str) -> str | None:
    for part in args.split(","):
        name, _, value = part.partition("=")
        if name.strip() == key and value:
            return value.strip()
    return None


def short_model_name(model: str) -> str:
    return model.rstrip("/").rsplit("/", 1)[-1]


def configured_name(default_name: str, configured_model: str, default_model: str) -> str:
    if short_model_name(configured_model) == short_model_name(default_model):
        return default_name
    return short_model_name(configured_model)


def jobs() -> list[dict]:
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.1-pro-preview")
    gpt_model = os.environ.get("GPT_MODEL", os.environ.get("MODEL", "gpt-5.5"))
    qwen_args = os.environ.get("QWEN_MODEL_ARGS", "pretrained=Qwen/Qwen3.5-9B,dtype=bfloat16,enable_thinking=False")
    gemma_args = os.environ.get("GEMMA_MODEL_ARGS", "pretrained=google/gemma-3-12b-it,dtype=bfloat16,max_length=4096")
    qwen_model = model_arg(qwen_args, "pretrained") or "Qwen/Qwen3.5-9B"
    gemma_model = model_arg(gemma_args, "pretrained") or "google/gemma-3-12b-it"
    return [
        {
            "name": configured_name("Gemini 3.1 Pro", gemini_model, "gemini-3.1-pro-preview"),
            "model": "litellm-chat-completions",
            "args": litellm_args(gemini_model) + ",eos_string=</s>",
            "out": Path("llm/evals/gemini31_pro"),
            "gemini": True,
            "local": False,
        },
        {
            "name": configured_name("GPT-5.5", gpt_model, "gpt-5.5"),
            "model": "openai-chat-completions",
            "args": openai_args(gpt_model, os.environ.get("OPENAI_BASE_URL")),
            "out": Path("llm/evals/gpt55"),
            "local": False,
        },
        {
            "name": configured_name("Qwen 3.5 9B", qwen_model, "Qwen/Qwen3.5-9B"),
            "model": "hf",
            "args": qwen_args,
            "out": Path("llm/evals/qwen35_9b_hf"),
            "device": os.environ.get("DEVICE", "cpu"),
            "local": True,
        },
        {
            "name": configured_name("Gemma 3 12B", gemma_model, "google/gemma-3-12b-it"),
            "model": "hf",
            "args": gemma_args,
            "out": Path("llm/evals/gemma3_12b_hf"),
            "device": os.environ.get("DEVICE", "cpu"),
            "local": True,
        },
    ]


def command(job: dict, limit: str | None) -> list[str]:
    cmd = [
        *lm_eval(),
        "--model",
        job["model"],
        "--model_args",
        job["args"],
        "--tasks",
        TASK,
        "--include_path",
        "eval_tasks",
        "--output_path",
        job["out"].as_posix(),
        "--batch_size",
        os.environ.get("BATCH_SIZE", "1"),
        "--log_samples",
        "--apply_chat_template",
    ]
    if job.get("device"):
        cmd += ["--device", job["device"]]
    if limit:
        cmd += ["--limit", limit]
    return cmd


def accuracy(out: Path, started: float) -> tuple[float | None, float | None, int | None, Path | None]:
    files = [p for p in (ROOT / out).glob("**/results_*.json") if p.stat().st_mtime >= started - 1]
    if not files:
        return None, None, None, None
    path = max(files, key=lambda p: p.stat().st_mtime)
    result = json.loads(path.read_text(encoding="utf-8")).get("results", {}).get(TASK, {})
    value = next((v for k, v in result.items() if k.startswith("exact_match") and "stderr" not in k), None)
    stderr = next((v for k, v in result.items() if k.startswith("exact_match_stderr")), None)
    sample_len = result.get("sample_len")
    return (
        float(value) if value is not None else None,
        float(stderr) if stderr is not None else None,
        int(sample_len) if sample_len is not None else None,
        path,
    )


def env_for(job: dict) -> dict[str, str]:
    env = os.environ.copy()
    if job.get("gemini"):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running Gemini eval.")
        env.setdefault("GEMINI_API_KEY", key)
        env.setdefault("GOOGLE_API_KEY", key)
    return env


def run(job: dict, limit: str | None, local_lock: threading.Lock) -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{job['out'].name}.log"
    cmd = command(job, limit)
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n")
        handle.flush()
        if job.get("local"):
            handle.write("# Waiting for local model lock; local models are serialized.\n")
            handle.flush()
            with local_lock:
                proc = subprocess.run(cmd, cwd=ROOT, env=env_for(job), stdout=handle, stderr=subprocess.STDOUT, text=True)
        else:
            proc = subprocess.run(cmd, cwd=ROOT, env=env_for(job), stdout=handle, stderr=subprocess.STDOUT, text=True)
    acc, stderr, sample_len, result_file = accuracy(job["out"], started)
    return {
        "name": job["name"],
        "accuracy": acc,
        "stderr": stderr,
        "sample_len": sample_len,
        "status": "ok" if proc.returncode == 0 and acc is not None else f"exit {proc.returncode}",
        "seconds": time.time() - started,
        "log": log,
        "result": result_file,
    }


def format_accuracy(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.2f}%"


def format_ci95(value: float | None, stderr: float | None) -> str:
    if value is None or stderr is None:
        return "-"
    low = max(0.0, value - 1.96 * stderr)
    high = min(1.0, value + 1.96 * stderr)
    return f"{low * 100:.2f}-{high * 100:.2f}%"


def print_table(rows: list[dict]) -> None:
    table = [
        (
            row["name"],
            format_accuracy(row["accuracy"]),
            format_ci95(row["accuracy"], row.get("stderr")),
            row["status"],
            "-" if row.get("sample_len") is None else str(row["sample_len"]),
            f"{round(row['seconds'] // 60):.0f}:{round(row['seconds'] % 60):02.0f}",
            row["log"].as_posix(),
        )
        for row in rows
    ]
    headers = ("Model", "Accuracy", "95% CI", "Status", "N", "Time", "Log")
    widths = [max(len(x) for x in col) for col in zip(headers, *table, strict=False)]
    print("\nFinal accuracy:\n")
    print("  " + "  ".join(x.ljust(w) for x, w in zip(headers, widths, strict=True)))
    print("  " + "  ".join("-" * w for w in widths))
    for row in table:
        print("  " + "  ".join(x.ljust(w) for x, w in zip(row, widths, strict=True)))


def main() -> int:
    if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
        print("usage: python3 run_evals.py [limit]\n\nEnvironment: DEVICE, BATCH_SIZE, EVAL_WORKERS, *_MODEL_ARGS, API keys.")
        return 0
    start_time = time.monotonic()
    limit = sys.argv[1] if len(sys.argv) > 1 else None
    all_jobs = jobs()
    print("Launching evals:")
    for job in all_jobs:
        print(f"- {job['name']}")

    local_lock = threading.Lock()
    with futures.ThreadPoolExecutor(max_workers=int(os.environ.get("EVAL_WORKERS", "4"))) as pool:
        by_name = {future: job for job in all_jobs for future in [pool.submit(run, job, limit, local_lock)]}
        results = {}
        for future in futures.as_completed(by_name):
            job = by_name[future]
            try:
                results[job["name"]] = future.result()
            except Exception as exc:
                results[job["name"]] = {"name": job["name"], "accuracy": None, "stderr": None, "sample_len": None, "status": str(exc), "seconds": 0, "log": LOG_DIR / f"{job['out'].name}.log"}
            row = results[job["name"]]
            print(f"[{row['status']}] {row['name']} accuracy={format_accuracy(row['accuracy'])}")

    ordered = [results[job["name"]] for job in all_jobs]
    print_table(ordered)
    print(f"\nTotal execution time: {time.monotonic() - start_time:.1f}s")
    return 1 if any(row["status"] != "ok" for row in ordered) else 0


if __name__ == "__main__":
    raise SystemExit(main())
