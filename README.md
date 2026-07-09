# NormaCAT-QA

Catalan normative-question dataset generated from Optimot cards.

## Contents

- `generate_base.py`: base candidate generator.
- `filter_copus.py`: small-model filter for generated candidates.
- `run_evals.py`: parallel runner for the four model evals.
- `optimot.sh`: convenience wrapper for the generator.
- `data/`: generated JSONL, pretty JSON, text exports, rejected items, and model answer reports.
- `eval_tasks/`: static lm-eval task YAML files.
- `optimot_eval_*.sh`: model-specific lm-eval helpers.

The generator reads source Optimot cards from `softcatala/optimot-linguistic-data`
on Hugging Face by default.

## Regenerate

```bash
./optimot.sh --max-samples 300
FILTER_DEVICE=cpu python3 filter_copus.py --max-samples 100
```

Useful options:

```bash
python3 generate_base.py --help
./optimot.sh --help
python3 filter_copus.py --help
python3 run_evals.py --help
```

The generator writes candidates to `data/optimotqa_candidates.jsonl`.
The filter writes the final eval dataset to `data/optimotqa_llm.jsonl`.
The lm-eval task definition is static at `eval_tasks/optimotqa_llm_gen.yaml`.
