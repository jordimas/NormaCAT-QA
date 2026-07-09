#!/usr/bin/env python3
"""Build higher-quality Optimot multiple-choice items with an LLM.

The script reads Optimot cards from the Hugging Face dataset by default, asks an
OpenAI-compatible chat model to turn each card into one natural Catalan question
with three concise choices, and writes dataset artifacts under data/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HF_DATASET_PAGE = "https://huggingface.co/datasets/softcatala/optimot-linguistic-data"
HF_JSONL_URL = f"{HF_DATASET_PAGE}/resolve/main/optimot.jsonl"
DISTRACTOR_COUNT = 2
CHOICE_LETTERS = ("A", "B", "C")


@dataclass(frozen=True)
class OptimotCard:
    fitxa: str
    last_version: str
    title: str
    answer: str
    source: str = ""
    source_id: str = ""
    source_url: str = ""
    download_date: str = ""


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def record_from_row(row: dict[str, Any]) -> OptimotCard | None:
    title = clean_text(row.get("Títol"))
    answer = clean_text(row.get("Resposta"))
    if not title or not answer:
        return None
    return OptimotCard(
        fitxa=clean_text(row.get("Fitxa")),
        last_version=clean_text(row.get("Darrera versió")),
        title=title,
        answer=answer,
        source=clean_text(row.get("source")),
        source_id=clean_text(row.get("source_id")),
        source_url=clean_text(row.get("source_url")),
        download_date=clean_text(row.get("download_date")),
    )


def records_from_jsonl_text(text: str, source: str) -> list[OptimotCard]:
    records: list[OptimotCard] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSONL in {source} at line {line_number}: {exc}") from exc
        if not isinstance(item, dict):
            continue
        record = record_from_row(item)
        if record:
            records.append(record)
    return records


def load_records() -> list[OptimotCard]:
    try:
        with urllib.request.urlopen(HF_JSONL_URL, timeout=90) as response:
            text = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not download Optimot source data from {HF_JSONL_URL}: {exc}") from exc

    records = records_from_jsonl_text(text, HF_JSONL_URL)
    if not records:
        raise SystemExit(f"No Optimot records found in {HF_JSONL_URL}")
    return records


def dedupe_records(records: list[OptimotCard]) -> list[OptimotCard]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[OptimotCard] = []
    for record in records:
        key = (record.fitxa, record.title, record.answer)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{truncated}..."


SYSTEM_PROMPT = """\
Ets un lingüista que crea preguntes d'avaluació sobre normativa catalana.

Converteix una fitxa d'Optimot en UNA pregunta de tipus test.
Has de basar-te exclusivament en la resposta font. No inventis normes.

Requisits:
- Escriu en català.
- La pregunta ha de ser natural, autònoma, clara i concisa.
- Evita introduccions llargues com "Quina és la resposta normativa adequada...".
- No mencionis Optimot ni "fitxa".
- Escriu una resposta correcta curta i dues respostes incorrectes molt plausibles.
- Les tres respostes han de ser afirmacions concretes, no metarespostes.
- No facis servir cap opció del tipus "no es pot determinar" o "depèn del context"
  llevat que aquesta sigui realment la norma de la resposta font.
- Les tres opcions han de tenir una llargada semblant.
- Exactament una opció ha de ser correcta.
- Si la fitxa no es pot convertir en una pregunta clara, marca usable=false.

Qualitat dels distractors:
- Els distractors han de ser forts: un parlant avançat de català hi podria dubtar.
- Han de pertànyer a la mateixa categoria de resposta que la correcta
  (forma normativa, abreviatura, pronom, preposició, topònim, ús verbal, etc.).
- Mantén el mateix patró sintàctic i el mateix format en les tres opcions.
  Si una opció porta cometes, punt final, abreviatura, majúscules o minúscules,
  les altres han de seguir un format comparable.
- Si el títol o la resposta font contraposa formes concretes, fes servir aquestes
  formes com a base dels distractors.
- Crea errors normatius propers: canvi de grafia, accent, preposició, pronom,
  flexió, article, majúscula/minúscula, puntuació, abreviació o distinció
  oficial/normativa.
- Evita distractors absurds, massa generals, d'un altre tema, o fàcils de
  descartar per sentit comú.
- Evita opcions que només es diferenciïn perquè una diu "sempre", "mai" o
  "únicament", tret que aquest sigui el contrast real de la fitxa.
- Si no pots crear dues alternatives incorrectes però fortes, marca usable=false.

Retorna només JSON vàlid amb aquesta forma:
{
  "usable": true,
  "question": "...",
  "correct_answer": "...",
  "distractors": ["...", "..."],
  "rationale": "..."
}

Si no és usable:
{
  "usable": false,
  "reason": "..."
}
"""


def clean_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float | None,
    timeout: int,
) -> str:
    url = chat_completions_url(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))

    return body["choices"][0]["message"]["content"]


def chat_completions_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return base_url + "/chat/completions"


def user_prompt(record) -> str:
    return f"""\
Fitxa: {record.fitxa}
Darrera versió: {record.last_version}
Títol original: {record.title}

Resposta font:
{truncate_text(record.answer, 2200)}
"""


def parse_llm_json(text: str) -> dict[str, Any]:
    try:
        value = json.loads(clean_json_text(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("top-level JSON is not an object")
    return value


def validate_generated_item(item: dict[str, Any]) -> tuple[bool, str | None]:
    if item.get("usable") is False:
        return False, str(item.get("reason") or "marked unusable")
    if item.get("usable") is not True:
        return False, "missing usable=true"

    question = item.get("question")
    correct = item.get("correct_answer")
    distractors = item.get("distractors")
    rationale = item.get("rationale")

    if not isinstance(question, str) or len(question.strip()) < 12:
        return False, "invalid question"
    if len(question.strip()) > 160:
        return False, "question too long"
    if not isinstance(correct, str) or not correct.strip():
        return False, "invalid correct_answer"
    if not isinstance(distractors, list) or len(distractors) != DISTRACTOR_COUNT:
        return False, f"distractors must contain exactly {DISTRACTOR_COUNT} strings"
    if any(not isinstance(d, str) or not d.strip() for d in distractors):
        return False, "invalid distractor"
    if not isinstance(rationale, str) or len(rationale.strip()) < 3:
        return False, "invalid rationale"

    choices = [correct, *distractors]
    normalized = {re.sub(r"\s+", " ", choice).strip() for choice in choices}
    if len(normalized) != DISTRACTOR_COUNT + 1:
        return False, "duplicate choices"

    char_counts = [len(choice.strip()) for choice in choices]
    if min(char_counts) / max(char_counts) < 0.45:
        return False, "choice lengths too different"

    word_counts = [len(re.findall(r"\S+", choice)) for choice in choices]
    if max(word_counts) - min(word_counts) > max(6, round(max(word_counts) * 0.5)):
        return False, "choice word counts too different"

    forbidden = ("no es pot determinar", "no es pot saber", "cal més context")
    if any(any(token in choice.lower() for token in forbidden) for choice in choices):
        return False, "contains abstention-style choice"

    return True, None


def generated_to_sample(record, item: dict[str, Any], index: int, rng: random.Random) -> dict:
    choices = [
        item["correct_answer"].strip(),
        *(distractor.strip() for distractor in item["distractors"]),
    ]
    correct_text = choices[0]
    rng.shuffle(choices)

    return {
        "id": re.sub(r"[^0-9a-zA-Z]+", "_", f"optimot_llm_{record.fitxa or index}").strip("_"),
        "fitxa": record.fitxa,
        "last_version": record.last_version,
        "source_title": record.title,
        "source_answer": record.answer,
        "source": record.source,
        "source_id": record.source_id,
        "source_url": record.source_url,
        "download_date": record.download_date,
        "question": item["question"].strip(),
        "choices": choices,
        "answer": choices.index(correct_text),
        "answer_text": correct_text,
        "rationale": item["rationale"].strip(),
        "choice_mode": "llm",
    }


def letters_for_choices(choice_count: int) -> tuple[str, ...]:
    if choice_count < 1 or choice_count > len(CHOICE_LETTERS):
        raise ValueError(f"unsupported choice count: {choice_count}")
    return CHOICE_LETTERS[:choice_count]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_pretty_json(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_human_text(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []

    for index, row in enumerate(rows, start=1):
        answer_index = int(row["answer"])
        choices = row["choices"]
        letters = letters_for_choices(len(choices))
        lines = [
            f"{index}. Pregunta: {row['question']}",
            "",
        ]
        for choice_index, (letter, choice) in enumerate(zip(letters, choices)):
            marker = " [correcta]" if choice_index == answer_index else ""
            lines.append(f"{letter}. {choice}{marker}")
        lines.extend(["", f"Font: fitxa {row.get('fitxa') or '-'}; {row.get('source_title') or '-'}"])
        blocks.append("\n".join(lines))

    path.write_text(("\n\n" + "-" * 80 + "\n\n").join(blocks) + "\n", encoding="utf-8")


def generate_one(args, record) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(record)},
    ]
    last_error: Exception | None = None
    for attempt in range(args.retries + 1):
        try:
            raw = chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                timeout=args.timeout,
            )
            return parse_llm_json(raw)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            last_error = exc
            if attempt < args.retries:
                time.sleep(args.retry_sleep * (attempt + 1))
    raise RuntimeError(str(last_error))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate high-quality Optimot lm-eval items with an LLM."
    )
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.5"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature. Omitted by default for GPT-5.x compatibility.",
    )
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--jsonl-out", type=Path, default=Path("data/optimotqa_candidates.jsonl"))
    parser.add_argument("--pretty-json-out", type=Path, default=Path("data/optimotqa_candidates.pretty.json"))
    parser.add_argument("--text-out", type=Path, default=Path("data/optimotqa_candidates.txt"))
    parser.add_argument("--rejected-out", type=Path, default=Path("data/optimotqa_candidates.rejected.jsonl"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if not args.api_key:
        raise SystemExit("OPENAI_API_KEY is required, or pass --api-key.")
    if args.max_samples < 1:
        raise SystemExit("--max-samples must be positive.")

    records = dedupe_records(load_records())
    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(records)

    samples: list[dict] = []
    rejected: list[dict] = []

    for record in records:
        if len(samples) >= args.max_samples:
            break
        try:
            item = generate_one(args, record)
            usable, reason = validate_generated_item(item)
            if not usable:
                rejected.append({"fitxa": record.fitxa, "title": record.title, "reason": reason, "raw": item})
                continue
            sample = generated_to_sample(record, item, len(samples), rng)
            samples.append(sample)
            print(f"[OK] {len(samples)}/{args.max_samples} {record.fitxa} {record.title}", flush=True)
        except Exception as exc:
            rejected.append({"fitxa": record.fitxa, "title": record.title, "reason": str(exc)})
            print(f"[REJECT] {record.fitxa} {exc}", file=sys.stderr, flush=True)

    write_jsonl(args.jsonl_out, samples)
    write_pretty_json(args.pretty_json_out, samples)
    write_human_text(args.text_out, samples)
    write_jsonl(args.rejected_out, rejected)

    print(f"Written samples: {len(samples)}", flush=True)
    print(f"Rejected records: {len(rejected)}", flush=True)
    print(f"JSONL: {args.jsonl_out}", flush=True)
    print(f"Pretty JSON: {args.pretty_json_out}", flush=True)
    print(f"Human text: {args.text_out}", flush=True)
    print(f"Rejected JSONL: {args.rejected_out}", flush=True)

    if len(samples) < args.max_samples:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
