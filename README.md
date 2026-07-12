# NormaCAT-QA

## Goal

NormaCAT-QA is a compact, reproducible benchmark for evaluating LLMs on Catalan
normative language decisions. It converts Optimot cards into paraphrased
multiple-choice questions with plausible distractors, then filters out items
that leak source wording or are too easy for small local models. The dataset is
intended for evaluation and diagnostics, not for model training.

## Contents

- `generate_candidates.py`: base candidate generator.
- `filter_copus.py`: small-model filter for generated candidates.
- `run_evals.py`: parallel runner for the four model evals.
- `data/`: generated JSONL, pretty JSON, text exports, rejected items, and model answer reports.
- `eval_tasks/`: static lm-eval task YAML files.

The generator reads source cards from `softcatala/optimot-linguistic-data`
on Hugging Face by default.

## Generation and Filtering

- Candidate generation (`generate_candidates.py`):
  - Downloads Optimot cards and removes duplicates.
  - Asks an OpenAI-compatible model to create one three-option multiple-choice
    question.
  - Runs up to 6 concurrent calls by default (`--workers`) and accepts results
    in card order.
  - Validates that there is exactly one correct answer, plausible distractors,
    similarly sized options, and balanced answer positions.

- Filtering (`filter_copus.py`):
  - Scores each candidate with small Hugging Face models
    (`google/gemma-2-2b-it` and `Qwen/Qwen2.5-1.5B-Instruct` by default).
  - Rejects the candidate if any model solves the question.
  - Keeps only items that pass this filter and preserve answer-letter balance.

- Contamination controls:
  - The prompt forbids copying source phrases, examples, or options.
  - The validator rejects candidates when the answer appears in the title, the
    options copy the source answer, the question overlaps too much with the
    title, or the prompt reuses source-answer n-grams.
  - Rejected items are saved to `data/candidates.rejected.jsonl` and
    `data/dataset.filter_rejected.jsonl`.

## Regenerate

```bash
make generate
make filter
make eval
```

Useful options:

```bash
python3 generate_candidates.py --help
python3 filter_copus.py --help
python3 run_evals.py --help
```

The generator writes candidates to `data/candidates.jsonl`.
The filter writes the final eval dataset to `data/dataset.jsonl`.
The lm-eval task definition is static at `eval_tasks/normacatqa.yaml`.

## Benchmark details

- Task:
  - Each item is a three-option multiple-choice question derived from an Optimot
    card.
  - The model must answer with one letter: `A`, `B`, or `C`.
  - The tested capability is Catalan normative knowledge across lexicon, syntax,
    spelling, abbreviations, capitalization, toponyms, and related usage
    decisions.

- Metrics and baselines:
  - The metric is exact-match accuracy after extracting a single answer letter.
  - Random performance for the three-choice task is `33.3%`.
  - The default filtering baselines are `google/gemma-2-2b-it` and
    `Qwen/Qwen2.5-1.5B-Instruct`; items solved by either model are excluded.
  - `run_evals.py` reports evaluated sample count and an approximate 95%
    confidence interval using the standard error emitted by `lm-eval`.

- Score interpretation:
  - Scores measure performance on paraphrased, multiple-choice Catalan
    normative questions sourced from Optimot.
  - Scores should not be treated as an absolute measure of Catalan fluency,
    writing quality, translation ability, or real-world editorial competence.

- Limitations:
  - The benchmark is source-bound to Optimot and uses only three-option
    multiple-choice questions.
  - Results depend on the generation model, prompt, filtering models, and
    validation heuristics used to construct the dataset.
  - Once the dataset is public or locally available, contamination remains
    possible in future model training runs.

- Maintenance:
  - Regenerations should record the source snapshot, generation model, filtering
    models, script version, sample count, and evaluation commands.
  - Review periodically for saturation, broken replication steps, and
    user-reported issues.

- License:
  - No project license is currently specified. Add one before public release or
    redistribution.
