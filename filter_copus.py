#!/usr/bin/env python3
"""Filter NormaCAT-QA candidates with small Hugging Face models."""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


DEFAULT_FILTER_MODELS = ("google/gemma-2-2b-it", "Qwen/Qwen2.5-1.5B-Instruct")
LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSONL in {path} at line {line_number}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_pretty_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def render_eval_prompt(sample: dict[str, Any]) -> str:
    choices = sample["choices"]
    letters = LETTERS[: len(choices)]
    lines = [f"Pregunta: {sample['question']}", ""]
    for letter, choice in zip(letters, choices, strict=True):
        lines.append(f"{letter}. {choice}")
    lines.extend(["", f"Respon amb una sola lletra: {', '.join(letters)}.", ""])
    return "\n".join(lines)


def target_letter(sample: dict[str, Any]) -> str:
    return LETTERS[int(sample["answer"])]


def format_model_eval(results: list[dict[str, Any]]) -> str:
    parts = []
    for result in results:
        status = "correcte" if result["correct"] else "incorrecte"
        parts.append(f'{result["model"]}: {result["prediction"]} ({status})')
    return "; ".join(parts)


def format_discard_rate(discarded: int, evaluated: int) -> str:
    return "descartats pel filtre: 0/0 (0.0%)" if evaluated < 1 else f"descartats pel filtre: {discarded}/{evaluated} ({discarded / evaluated:.1%})"


def write_human_text(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for index, row in enumerate(rows, start=1):
        answer_index = int(row["answer"])
        lines = [f"{index}. Pregunta: {row['question']}", ""]
        for choice_index, (letter, choice) in enumerate(zip(LETTERS, row["choices"])):
            marker = " [correcta]" if choice_index == answer_index else ""
            lines.append(f"{letter}. {choice}{marker}")
        if row.get("small_model_eval"):
            lines.extend(["", f"Models filtre: {format_model_eval(row['small_model_eval'])}"])
        lines.extend(["", f"Font: fitxa {row.get('fitxa') or '-'}; {row.get('source_title') or '-'}"])
        blocks.append("\n".join(lines))
    path.write_text(("\n\n" + "-" * 80 + "\n\n").join(blocks) + "\n", encoding="utf-8")


def parse_model_list(values: list[str] | None) -> list[str]:
    raw_values = values or [os.environ.get("FILTER_MODELS") or ",".join(DEFAULT_FILTER_MODELS)]
    models: list[str] = []
    for value in raw_values:
        models.extend(part.strip() for part in value.split(",") if part.strip())
    return models


def balanced_target_counts(total: int, choice_count: int) -> dict[int, int]:
    base = total // choice_count
    counts = {index: base for index in range(choice_count)}
    for index in range(total % choice_count):
        counts[index] += 1
    return counts


def target_counts_met(counts: Counter[int], target_counts: dict[int, int]) -> bool:
    return all(counts[index] >= target for index, target in target_counts.items())


def format_answer_counts(counts: Counter[int]) -> str:
    return ", ".join(f"{LETTERS[index]}={counts[index]}" for index in range(len(LETTERS)) if counts[index])


def resolve_devices(device_value: str, model_count: int, torch) -> list[str]:
    if device_value == "auto":
        return ["cuda" if torch.cuda.is_available() else "cpu"] * model_count

    devices = [part.strip() for part in device_value.split(",") if part.strip()]
    if len(devices) == 1:
        return devices * model_count
    if len(devices) != model_count:
        raise SystemExit("--device must be a single device or one comma-separated device per filter model.")
    return devices


def load_judges(args: argparse.Namespace):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Filtering requires torch and transformers.") from exc

    model_names = parse_model_list(args.filter_model)
    devices = resolve_devices(args.device, len(model_names), torch)
    judges = []
    for name, device in zip(model_names, devices, strict=True):
        tokenizer = AutoTokenizer.from_pretrained(name)
        model_kwargs: dict[str, Any] = {}
        if device.startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(name, **model_kwargs).to(device).eval()
        judges.append((name, tokenizer, model, torch, device))
    print("Filter models: " + ", ".join(f"{name} on {device}" for name, _, _, _, device in judges), flush=True)
    return judges


def filter_batch_size(device: str, text_count: int) -> int:
    env_value = os.environ.get("FILTER_BATCH_SIZE")
    if env_value:
        return max(1, int(env_value))
    return 1 if device.startswith("cuda") else text_count


def score_continuations(judge, prefix_ids, texts: list[str]) -> dict[str, float]:
    _, tokenizer, model, torch, device = judge
    continuations = [tokenizer(text, add_special_tokens=False).input_ids for text in texts]
    prefix_len = prefix_ids.shape[1]
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    scores: dict[str, float] = {}
    batch_size = filter_batch_size(device, len(texts))

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        batch_continuations = continuations[start : start + len(batch_texts)]
        max_len = prefix_len + max(len(ids) for ids in batch_continuations)
        input_ids = torch.full((len(batch_texts), max_len), pad_id, dtype=prefix_ids.dtype, device=device)
        attention_mask = torch.zeros((len(batch_texts), max_len), dtype=torch.long, device=device)

        for row, ids in enumerate(batch_continuations):
            length = prefix_len + len(ids)
            input_ids[row, :prefix_len] = prefix_ids[0]
            input_ids[row, prefix_len:length] = torch.tensor(ids, dtype=prefix_ids.dtype, device=device)
            attention_mask[row, :length] = 1

        with torch.no_grad():
            log_probs = torch.nn.functional.log_softmax(model(input_ids, attention_mask=attention_mask).logits, dim=-1)

        for row, (text, ids) in enumerate(zip(batch_texts, batch_continuations, strict=True)):
            scores[text] = sum(float(log_probs[row, prefix_len + i - 1, token_id].item()) for i, token_id in enumerate(ids))
    return scores


def judge_sample(judge, sample: dict[str, Any]) -> dict[str, Any]:
    name, tokenizer, _, _, device = judge
    prompt = render_eval_prompt(sample)
    if hasattr(tokenizer, "apply_chat_template"):
        prefix_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if hasattr(prefix_ids, "input_ids"):
            prefix_ids = prefix_ids.input_ids
        elif isinstance(prefix_ids, dict):
            prefix_ids = prefix_ids["input_ids"]
        prefix_ids = prefix_ids.to(device)
    else:
        prefix_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    letters = LETTERS[: len(sample["choices"])]
    variants = [variant for letter in letters for variant in (letter, f" {letter}")]
    variant_scores = score_continuations(judge, prefix_ids, variants)
    scores = {letter: max(variant_scores[letter], variant_scores[f" {letter}"]) for letter in letters}
    prediction = max(scores, key=scores.get)
    return {
        "model": name,
        "prediction": prediction,
        "target": target_letter(sample),
        "correct": prediction == target_letter(sample),
        "scores": scores,
    }


def run_filter(judges, sample: dict[str, Any], *, workers: int = 1) -> list[dict[str, Any]]:
    if workers > 1 and len(judges) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(judges))) as executor:
            return list(executor.map(lambda judge: judge_sample(judge, sample), judges))

    results = []
    for judge in judges:
        result = judge_sample(judge, sample)
        results.append(result)
        if result["correct"]:
            break
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter NormaCAT-QA candidates with small HF models.")
    parser.add_argument("--input", type=Path, default=Path("data/candidates.jsonl"))
    parser.add_argument("--max-samples", type=int, default=100, help="Accepted sample target. Use 0 to keep all accepted.")
    parser.add_argument("--jsonl-out", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--pretty-json-out", type=Path, default=Path("data/dataset.pretty.json"))
    parser.add_argument("--text-out", type=Path, default=Path("data/dataset.txt"))
    parser.add_argument("--rejected-out", type=Path, default=Path("data/dataset.filter_rejected.jsonl"))
    parser.add_argument("--filter-model", action="append", default=None, help="HF filter model. Repeat or pass commas.")
    parser.add_argument("--device", default=os.environ.get("FILTER_DEVICE", "cpu"))
    parser.add_argument("--filter-workers", type=int, default=1, help="Filter model workers. Use 2 to run both default models in parallel.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start_time = time.monotonic()
    if args.max_samples < 0:
        raise SystemExit("--max-samples must be non-negative.")
    if args.filter_workers < 1:
        raise SystemExit("--filter-workers must be positive.")

    candidates = read_jsonl(args.input)
    judges = load_judges(args)
    target_count = None if args.max_samples == 0 else args.max_samples
    choice_count = len(candidates[0]["choices"]) if candidates else 3
    target_answer_counts = None if target_count is None else balanced_target_counts(target_count, choice_count)
    accepted_answer_counts: Counter[int] = Counter()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    discarded = 0
    evaluated = 0

    for sample in candidates:
        if target_answer_counts is not None and target_counts_met(accepted_answer_counts, target_answer_counts):
            break

        answer_index = int(sample["answer"])
        if target_answer_counts is not None and accepted_answer_counts[answer_index] >= target_answer_counts[answer_index]:
            rejected.append(
                {
                    "fitxa": sample.get("fitxa", ""),
                    "title": sample.get("source_title", ""),
                    "reason": "answer position bucket already full for balanced output",
                    "sample": sample,
                }
            )
            continue

        small_results = run_filter(judges, sample, workers=args.filter_workers)
        evaluated += 1
        annotated = {**sample, "small_model_eval": small_results}
        if any(result["correct"] for result in small_results):
            discarded += 1
            rejected.append(
                {
                    "fitxa": sample.get("fitxa", ""),
                    "title": sample.get("source_title", ""),
                    "reason": "at least one filter model solved the sample",
                    "sample": annotated,
                    "small_model_eval": small_results,
                }
            )
            print(
                f"[FILTER] {sample.get('fitxa', '-')} discarded; "
                f"{format_model_eval(small_results)}; {format_discard_rate(discarded, evaluated)}",
                flush=True,
            )
            continue

        accepted.append(annotated)
        accepted_answer_counts[answer_index] += 1
        print(
            f"[OK] {len(accepted)}"
            f"{'' if target_count is None else f'/{target_count}'} "
            f"{sample.get('fitxa', '-')} {sample.get('source_title', '')}; "
            f"{format_discard_rate(discarded, evaluated)}",
            flush=True,
        )

    write_jsonl(args.jsonl_out, accepted)
    write_pretty_json(args.pretty_json_out, accepted)
    write_human_text(args.text_out, accepted)
    write_jsonl(args.rejected_out, rejected)

    print(f"Candidates evaluated: {evaluated}", flush=True)
    print(f"Accepted samples: {len(accepted)}", flush=True)
    print(f"Accepted answer positions: {format_answer_counts(accepted_answer_counts)}", flush=True)
    print(format_discard_rate(discarded, evaluated), flush=True)
    print(f"JSONL: {args.jsonl_out}", flush=True)
    print(f"Pretty JSON: {args.pretty_json_out}", flush=True)
    print(f"Human text: {args.text_out}", flush=True)
    print(f"Rejected JSONL: {args.rejected_out}", flush=True)
    print(f"Total execution time: {time.monotonic() - start_time:.1f}s", flush=True)

    return 1 if target_count is not None and len(accepted) < target_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
