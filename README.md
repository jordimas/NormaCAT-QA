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
