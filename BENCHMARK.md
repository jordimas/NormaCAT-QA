# NormaCAT-QA Benchmark Card

## Purpose

NormaCAT-QA evaluates whether language models can answer Catalan normative
language questions. It is intended for model evaluation and diagnostics, not for
training or broad claims about general Catalan ability.

## Task

Each item is a three-option multiple-choice question derived from an Optimot
card. The model receives a standalone Catalan question and must answer with one
letter: `A`, `B`, or `C`.

The tested capability is the application of Catalan normative knowledge across
lexicon, syntax, spelling, abbreviations, capitalization, toponyms, and related
usage decisions.

## Data Source

The source data is `softcatala/optimot-linguistic-data` from Hugging Face. The
generator stores source metadata such as Optimot card id, title, source URL,
last version, and download date in the generated artifacts.

## Construction

`generate_candidates.py` downloads Optimot cards, removes duplicates, and asks
an OpenAI-compatible model to generate one paraphrased multiple-choice item per
card. The generator validates item shape, answer uniqueness, distractor
plausibility, choice length balance, answer-position balance, and source
independence.

`filter_copus.py` then scores candidates with small local Hugging Face models.
Candidates solved by any filter model are rejected, so the final set focuses on
items that are not trivial for the configured small-model filters.

## Contamination Controls

The generator prompt forbids copying source wording, examples, or options. The
validator rejects candidates when the answer appears in the source title, an
option copies the source answer, the question overlaps too much with the title,
or the full prompt reuses source-answer n-grams. Rejected candidates are kept in
`data/candidates.rejected.jsonl` and `data/dataset.filter_rejected.jsonl`.

## Metrics

The benchmark reports exact-match accuracy after extracting a single answer
letter. Random performance for the three-choice task is `33.3%`. `run_evals.py`
also reports the number of evaluated samples and an approximate 95% confidence
interval using the standard error emitted by `lm-eval`.

## Baselines

The default filtering baselines are `google/gemma-2-2b-it` and
`Qwen/Qwen2.5-1.5B-Instruct`; any item solved by either model is excluded from
the final dataset. Human expert performance has not been measured yet.

## Replication

The canonical workflow is:

```bash
make generate
make filter
make eval
```

Useful configuration is exposed through script flags and environment variables;
run `python3 generate_candidates.py --help`, `python3 filter_copus.py --help`,
and `python3 run_evals.py --help` for details.

## Score Interpretation

Scores should be interpreted as performance on paraphrased, multiple-choice
Catalan normative questions sourced from Optimot. They should not be treated as
an absolute measure of Catalan fluency, writing quality, translation ability, or
real-world editorial competence.

## Limitations

NormaCAT-QA is source-bound to Optimot, uses only three-option multiple-choice
questions, and depends on the generation model, prompt, filtering models, and
validation heuristics used to construct it. Because the final dataset is public
or locally available once released, benchmark contamination remains possible in
future model training runs.

## Maintenance

When regenerating or releasing the benchmark, record the source snapshot,
generation model, filtering models, script version, sample count, and evaluation
commands. Review the benchmark periodically for saturation, broken replication
steps, and user-reported issues.

## License

No project license is currently specified. Add a license before public release
or redistribution.
