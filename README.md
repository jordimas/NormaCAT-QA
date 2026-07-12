# NormaCAT-QA

Catalan normative-question dataset generated from Optimot cards.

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
- `BENCHMARK.md`: benchmark card with scope, metrics, limitations, and replication notes.
- `data/`: generated JSONL, pretty JSON, text exports, rejected items, and model answer reports.
- `eval_tasks/`: static lm-eval task YAML files.

The generator reads source cards from `softcatala/optimot-linguistic-data`
on Hugging Face by default.

## Generació i filtratge

- Generació de candidats (`generate_candidates.py`):
  - Baixa fitxes d'Optimot i elimina duplicats.
  - Demana a un model OpenAI-compatible una pregunta tipus test amb tres opcions.
  - Fa fins a 6 crides concurrents per defecte (`--workers`) i accepta els
    resultats en ordre de fitxa.
  - Valida que hi hagi una sola resposta correcta, distractors plausibles,
    opcions de llargada similar i posicions de resposta equilibrades.

- Filtratge (`filter_copus.py`):
  - Puntua cada candidat amb models petits de Hugging Face
    (`google/gemma-2-2b-it` i `Qwen/Qwen2.5-1.5B-Instruct` per defecte).
  - Descarta el candidat si algun model resol la pregunta.
  - Conserva només els ítems que passen aquest filtre i mantenen l'equilibri de
    lletres.

- Mesures contra contaminació:
  - El prompt prohibeix copiar frases, exemples o opcions de la font.
  - El validador rebutja candidats en què la resposta apareix al títol, les
    opcions copien la resposta font, la pregunta solapa massa amb el títol o el
    prompt reutilitza n-grames de la resposta.
  - Els rebutjos es guarden a `data/candidates.rejected.jsonl` i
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
