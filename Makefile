BASE_SAMPLES ?= 300
FILTER_SAMPLES ?= 100
DEVICE ?= cpu
LIMIT ?=
UV_RUN ?= uv run
DATASET ?= data/dataset.jsonl

.PHONY: all generate filter eval

all: generate filter eval

generate:
	$(UV_RUN) python generate_candidates.py --max-samples $(BASE_SAMPLES)

filter:
	FILTER_DEVICE=$(DEVICE) $(UV_RUN) python filter_copus.py --max-samples $(FILTER_SAMPLES)

eval:
	@awk 'END {print "Eval samples in $(DATASET): " NR}' $(DATASET)
	DEVICE=$(DEVICE) $(UV_RUN) python run_evals.py $(LIMIT)
