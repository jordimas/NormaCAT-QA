#!/usr/bin/env python3
"""Build higher-quality Optimot multiple-choice items with an LLM.

The script reads Optimot cards from the Hugging Face dataset by default, asks an
OpenAI-compatible chat model to turn each card into one natural Catalan question
with three concise choices, and writes dataset artifacts under data/.
"""

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


HF_DATASET_PAGE = "https://huggingface.co/datasets/softcatala/optimot-linguistic-data"
HF_JSONL_URL = f"{HF_DATASET_PAGE}/resolve/main/optimot.jsonl"
DISTRACTOR_COUNT = 2
CHOICE_LETTERS = ("A", "B", "C")
SOURCE_COPY_MIN_CHARS = 8
SOURCE_NGRAM_TOKENS = 8
TITLE_OVERLAP_THRESHOLD = 0.35
OVERLAP_STOPWORDS = {
    "aquesta",
    "aquest",
    "aquests",
    "amb",
    "com",
    "correcta",
    "correcte",
    "davant",
    "del",
    "dels",
    "des",
    "dun",
    "duna",
    "els",
    "forma",
    "les",
    "per",
    "pregunta",
    "que",
    "quin",
    "quina",
    "sentit",
    "una",
}


@dataclass(frozen=True)
class OptimotCard:
    fitxa: str
    categoria: str
    last_version: str
    title: str
    answer: str
    source: str = ""
    source_id: str = ""
    source_url: str = ""
    download_date: str = ""


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_for_overlap(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def compact_length(value: str) -> int:
    return len(value.replace(" ", ""))


def contains_normalized(needle: object, haystack: object, *, min_chars: int) -> bool:
    normalized_needle = normalize_for_overlap(needle)
    if compact_length(normalized_needle) < min_chars:
        return False
    return normalized_needle in normalize_for_overlap(haystack)


def content_tokens(value: object) -> set[str]:
    return {
        token
        for token in normalize_for_overlap(value).split()
        if len(token) > 2 and token not in OVERLAP_STOPWORDS
    }


def high_title_overlap(question: str, title: str) -> bool:
    question_tokens = content_tokens(question)
    title_tokens = content_tokens(title)
    if not question_tokens or not title_tokens:
        return False
    if len(title_tokens) <= 2:
        return bool(question_tokens & title_tokens)
    overlap = len(question_tokens & title_tokens) / len(question_tokens | title_tokens)
    return overlap >= TITLE_OVERLAP_THRESHOLD


def contains_source_ngram(prompt: str, source_answer: str, *, token_count: int = SOURCE_NGRAM_TOKENS) -> bool:
    prompt_tokens = normalize_for_overlap(prompt).split()
    if len(prompt_tokens) < token_count:
        return False
    source = f" {normalize_for_overlap(source_answer)} "
    for index in range(len(prompt_tokens) - token_count + 1):
        ngram = " ".join(prompt_tokens[index : index + token_count])
        if compact_length(ngram) >= SOURCE_COPY_MIN_CHARS and f" {ngram} " in source:
            return True
    return False


def load_records() -> list[OptimotCard]:
    try:
        with urllib.request.urlopen(HF_JSONL_URL, timeout=90) as response:
            text = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not download Optimot source data from {HF_JSONL_URL}: {exc}") from exc

    records: list[OptimotCard] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSONL in {HF_JSONL_URL} at line {line_number}: {exc}") from exc
        title, answer = clean_text(row.get("Títol")), clean_text(row.get("Resposta"))
        if title and answer:
            records.append(
                OptimotCard(
                    fitxa=clean_text(row.get("Fitxa")),
                    categoria=clean_text(row.get("Categoria")),
                    last_version=clean_text(row.get("Darrera versió")),
                    title=title,
                    answer=answer,
                    source=clean_text(row.get("source")),
                    source_id=clean_text(row.get("source_id")),
                    source_url=clean_text(row.get("source_url")),
                    download_date=clean_text(row.get("download_date")),
                )
            )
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
- No copiïs frases, exemples ni opcions de la resposta font.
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
    base_url = base_url.rstrip("/")
    url = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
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


def validate_source_independence(item: dict[str, Any], record: OptimotCard) -> tuple[bool, str | None]:
    question = item["question"].strip()
    choices = [
        item["correct_answer"].strip(),
        *(distractor.strip() for distractor in item["distractors"]),
    ]
    prompt = " ".join([question, *choices])

    if contains_normalized(item["correct_answer"], record.title, min_chars=3):
        return False, "correct answer appears in source title"
    for choice in choices:
        if contains_normalized(choice, record.answer, min_chars=SOURCE_COPY_MIN_CHARS):
            return False, "choice copied from source answer"
    if high_title_overlap(question, record.title):
        return False, "question overlaps source title"
    if contains_source_ngram(prompt, record.answer):
        return False, "prompt reuses a source-answer phrase"

    return True, None


def validate_generated_item(item: dict[str, Any], record: OptimotCard) -> tuple[bool, str | None]:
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

    source_independent, reason = validate_source_independence(item, record)
    if not source_independent:
        return False, reason

    return True, None


def balanced_answer_positions(count: int, rng: random.Random) -> list[int]:
    positions = list(range(DISTRACTOR_COUNT + 1)) * (count // (DISTRACTOR_COUNT + 1))
    positions.extend(range(count % (DISTRACTOR_COUNT + 1)))
    rng.shuffle(positions)
    return positions


def generated_to_sample(record, item: dict[str, Any], index: int, rng: random.Random, answer_index: int) -> dict:
    correct_text = item["correct_answer"].strip()
    distractors = [distractor.strip() for distractor in item["distractors"]]
    rng.shuffle(distractors)

    choices: list[str | None] = [None] * (DISTRACTOR_COUNT + 1)
    choices[answer_index] = correct_text
    for choice_index in range(DISTRACTOR_COUNT + 1):
        if choices[choice_index] is None:
            choices[choice_index] = distractors.pop()
    final_choices = [choice or "" for choice in choices]

    return {
        "id": re.sub(r"[^0-9a-zA-Z]+", "_", f"sample_{record.fitxa or index}").strip("_"),
        "fitxa": record.fitxa,
        "categoria": record.categoria,
        "last_version": record.last_version,
        "source_title": record.title,
        "source_answer": record.answer,
        "source": record.source,
        "source_id": record.source_id,
        "source_url": record.source_url,
        "download_date": record.download_date,
        "question": item["question"].strip(),
        "choices": final_choices,
        "answer": answer_index,
        "answer_text": correct_text,
        "rationale": item["rationale"].strip(),
        "choice_mode": "llm",
    }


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
        letters = CHOICE_LETTERS[: len(choices)]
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


def iter_generated_items(
    args: argparse.Namespace,
    records: list[OptimotCard],
) -> Iterator[tuple[OptimotCard, dict[str, Any] | None, Exception | None]]:
    if args.workers == 1:
        for record in records:
            try:
                yield record, generate_one(args, record), None
            except Exception as exc:
                yield record, None, exc
        return

    worker_count = min(args.workers, len(records))
    if worker_count < 1:
        return

    pending: dict[int, Future[dict[str, Any]]] = {}
    next_submit = 0
    next_result = 0

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        def submit_until_full() -> None:
            nonlocal next_submit
            while next_submit < len(records) and len(pending) < worker_count:
                pending[next_submit] = executor.submit(generate_one, args, records[next_submit])
                next_submit += 1

        submit_until_full()

        while pending:
            future = pending.pop(next_result)
            record = records[next_result]
            try:
                yield record, future.result(), None
            except Exception as exc:
                yield record, None, exc
            next_result += 1
            submit_until_full()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate high-quality Optimot lm-eval items with an LLM."
    )
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Concurrent LLM requests. Results are still accepted in source order.",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"))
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
    parser.add_argument("--jsonl-out", type=Path, default=Path("data/candidates.jsonl"))
    parser.add_argument("--pretty-json-out", type=Path, default=Path("data/candidates.pretty.json"))
    parser.add_argument("--text-out", type=Path, default=Path("data/candidates.txt"))
    parser.add_argument("--rejected-out", type=Path, default=Path("data/candidates.rejected.jsonl"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    start_time = time.monotonic()

    if not args.api_key:
        raise SystemExit("OPENAI_API_KEY is required, or pass --api-key.")
    if args.max_samples < 1:
        raise SystemExit("--max-samples must be positive.")
    if args.workers < 1:
        raise SystemExit("--workers must be positive.")

    records = dedupe_records(load_records())
    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(records)
    answer_positions = balanced_answer_positions(args.max_samples, rng)

    samples: list[dict] = []
    rejected: list[dict] = []

    with closing(iter_generated_items(args, records)) as generated_items:
        while len(samples) < args.max_samples:
            try:
                record, item, error = next(generated_items)
            except StopIteration:
                break

            if error is not None:
                rejected.append(
                    {
                        "fitxa": record.fitxa,
                        "categoria": record.categoria,
                        "title": record.title,
                        "reason": str(error),
                    }
                )
                print(f"[REJECT] {record.fitxa} {error}", file=sys.stderr, flush=True)
                continue

            if item is None:
                continue

            usable, reason = validate_generated_item(item, record)
            if not usable:
                rejected.append(
                    {
                        "fitxa": record.fitxa,
                        "categoria": record.categoria,
                        "title": record.title,
                        "reason": reason,
                        "raw": item,
                    }
                )
                continue

            sample = generated_to_sample(record, item, len(samples), rng, answer_positions[len(samples)])
            samples.append(sample)
            print(f"[OK] {len(samples)}/{args.max_samples} {record.fitxa} {record.title}", flush=True)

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
    print(f"Total execution time: {time.monotonic() - start_time:.1f}s", flush=True)

    return 0 if samples else 1


if __name__ == "__main__":
    raise SystemExit(main())
