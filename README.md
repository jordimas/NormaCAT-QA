# NormaCAT-QA

Catalan normative-question dataset generated from Optimot cards.

## Contents

- `generate_candidates.py`: base candidate generator.
- `filter_copus.py`: small-model filter for generated candidates.
- `run_evals.py`: parallel runner for the four model evals.
- `data/`: generated JSONL, pretty JSON, text exports, rejected items, and model answer reports.
- `eval_tasks/`: static lm-eval task YAML files.

The generator reads source cards from `softcatala/optimot-linguistic-data`
on Hugging Face by default.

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

