BASE_SAMPLES ?= 300
FILTER_SAMPLES ?= 100
DEVICE ?= cpu
LIMIT ?=

.PHONY: generate filter eval

generate:
	python3 generate_base.py --max-samples $(BASE_SAMPLES)

filter:
	FILTER_DEVICE=$(DEVICE) python3 filter_copus.py --max-samples $(FILTER_SAMPLES)

eval:
	DEVICE=$(DEVICE) python3 run_evals.py $(LIMIT)
