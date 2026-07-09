#!/usr/bin/env python3
"""Run the four NormaCAT-QA evals in parallel and print accuracy."""

from __future__ import annotations

import concurrent.futures as futures
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK = "optimotqa_llm_gen"
LOG_DIR = ROOT / "llm/evals/run_all_logs"


def lm_eval() -> list[str]:
    if os.environ.get("LM_EVAL_BIN"):
        return shlex.split(os.environ["LM_EVAL_BIN"])
    if (ROOT / "llm/pyproject.toml").exists() and shutil.which("uv"):
        return ["uv", "--project", "llm", "run", "python", "-m", "lm_eval"]
    return [shutil.which("lm_eval") or shutil.which("lm-eval") or "python3", "-m", "lm_eval"] if not shutil.which("lm_eval") and not shutil.which("lm-eval") else [shutil.which("lm_eval") or shutil.which("lm-eval")]


def chat_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


def openai_args(model: str, base_url: str | None = None) -> str:
    parts = [f"model={model}"]
    if base_url:
        parts.append(f"base_url={chat_url(base_url)}")
    parts += [
        f"num_concurrent={os.environ.get('NUM_CONCURRENT', '1')}",
        f"max_retries={os.environ.get('MAX_RETRIES', '3')}",
        "tokenized_requests=False",
        f"max_gen_toks={os.environ.get('MAX_GEN_TOKS', '2048')}",
    ]
    return ",".join(parts)


def jobs() -> list[dict]:
    gemini_url = os.environ.get(
        "GEMINI_BASE_URL",
        os.environ.get("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
    )
    return [
        {
            "name": "Gemini 3.1 Pro",
            "model": "openai-chat-completions",
            "args": openai_args(os.environ.get("GEMINI_MODEL", "gemini-3.1-pro-preview"), gemini_url) + ",eos_string=</s>",
            "out": Path("llm/evals/optimot_gemini31_pro"),
            "gemini": True,
        },
        {
            "name": "GPT-5.5",
            "model": "openai-chat-completions",
            "args": openai_args(os.environ.get("GPT_MODEL", os.environ.get("MODEL", "gpt-5.5")), os.environ.get("OPENAI_BASE_URL")),
            "out": Path("llm/evals/optimot_gpt55"),
        },
        {
            "name": "Qwen 3.5 9B",
            "model": "hf",
            "args": os.environ.get("QWEN_MODEL_ARGS", "pretrained=Qwen/Qwen3.5-9B,dtype=bfloat16,enable_thinking=False"),
            "out": Path("llm/evals/optimot_qwen35_9b_hf"),
            "device": os.environ.get("DEVICE", "cpu"),
        },
        {
            "name": "Gemma 3 12B",
            "model": "hf",
            "args": os.environ.get("GEMMA_MODEL_ARGS", "pretrained=google/gemma-3-12b-it,dtype=bfloat16,max_length=4096"),
            "out": Path("llm/evals/optimot_gemma3_12b_hf"),
            "device": os.environ.get("DEVICE", "cpu"),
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


def accuracy(out: Path, started: float) -> tuple[float | None, Path | None]:
    files = [p for p in (ROOT / out).glob("**/results_*.json") if p.stat().st_mtime >= started - 1]
    if not files:
        return None, None
    path = max(files, key=lambda p: p.stat().st_mtime)
    result = json.loads(path.read_text(encoding="utf-8")).get("results", {}).get(TASK, {})
    value = next((v for k, v in result.items() if k.startswith("exact_match") and "stderr" not in k), None)
    return (float(value) if value is not None else None), path


def env_for(job: dict) -> dict[str, str]:
    env = os.environ.copy()
    if job.get("gemini"):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running Gemini eval.")
        env["OPENAI_API_KEY"] = key
    return env


def run(job: dict, limit: str | None) -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{job['out'].name}.log"
    cmd = command(job, limit)
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env_for(job), stdout=handle, stderr=subprocess.STDOUT, text=True)
    acc, result_file = accuracy(job["out"], started)
    return {
        "name": job["name"],
        "accuracy": acc,
        "status": "ok" if proc.returncode == 0 and acc is not None else f"exit {proc.returncode}",
        "seconds": time.time() - started,
        "log": log,
        "result": result_file,
    }


def print_table(rows: list[dict]) -> None:
    table = [
        (
            row["name"],
            "-" if row["accuracy"] is None else f"{row['accuracy'] * 100:.2f}%",
            row["status"],
            f"{round(row['seconds'] // 60):.0f}:{round(row['seconds'] % 60):02.0f}",
            row["log"].as_posix(),
        )
        for row in rows
    ]
    headers = ("Model", "Accuracy", "Status", "Time", "Log")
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
    limit = sys.argv[1] if len(sys.argv) > 1 else None
    all_jobs = jobs()
    print("Launching evals:")
    for job in all_jobs:
        print(f"- {job['name']}")

    with futures.ThreadPoolExecutor(max_workers=int(os.environ.get("EVAL_WORKERS", "4"))) as pool:
        by_name = {future: job for job in all_jobs for future in [pool.submit(run, job, limit)]}
        results = {}
        for future in futures.as_completed(by_name):
            job = by_name[future]
            try:
                results[job["name"]] = future.result()
            except Exception as exc:
                results[job["name"]] = {"name": job["name"], "accuracy": None, "status": str(exc), "seconds": 0, "log": LOG_DIR / f"{job['out'].name}.log"}
            print(f"[{results[job['name']]['status']}] {job['name']}")

    ordered = [results[job["name"]] for job in all_jobs]
    print_table(ordered)
    return 1 if any(row["status"] != "ok" for row in ordered) else 0


if __name__ == "__main__":
    raise SystemExit(main())
