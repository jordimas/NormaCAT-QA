BASE_SAMPLES ?= 10
FILTER_SAMPLES ?= 100
DEVICE ?= cpu
LIMIT ?=

.PHONY: generate filter eval

generate:
	python3 generate_candidates.py --max-samples $(BASE_SAMPLES)

filter:
	FILTER_DEVICE=$(DEVICE) python3 filter_copus.py --max-samples $(FILTER_SAMPLES)

eval:
	DEVICE=$(DEVICE) python3 run_evals.py $(LIMIT)
