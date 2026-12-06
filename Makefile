IMAGE := bondengine

.PHONY: run test test-hunt bench serve check local-run local-check
run:            ## one command: build + run on sample data
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

test:           ## run test suite inside the container
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest -q

test-hunt:      ## 2000 random examples per property (run before submitting)
	docker build -t $(IMAGE) .
	docker run --rm -e HYPOTHESIS_PROFILE=hunt $(IMAGE) pytest -q tests/test_invariants.py

bench:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python benchmarks/bench.py

serve:          ## HTTP API on http://localhost:8000 (docs at /docs)
	docker build -t $(IMAGE) .
	docker run --rm -p 8000:8000 $(IMAGE) uvicorn bondengine.api:app --host 0.0.0.0 --port 8000

check:          ## submission gate: clean build from scratch (no cache), then run + full tests
	docker build --no-cache -t $(IMAGE) .
	docker run --rm $(IMAGE)
	docker run --rm $(IMAGE) pytest -q

local-run:      ## without Docker (needs pip install -r requirements.txt)
	PYTHONPATH=src python -m bondengine.cli data/sample_termsheets.json

local-check:    ## Docker-free equivalent of `check`: fresh venv, exact pins, run + tests
	rm -rf .venv-check
	python3 -m venv .venv-check
	.venv-check/bin/pip install --no-cache-dir -r requirements.txt
	.venv-check/bin/pip check
	PYTHONPATH=src BONDENGINE_STRICT_ENV=1 .venv-check/bin/python -m bondengine.cli data/sample_termsheets.json
	PYTHONPATH=src BONDENGINE_STRICT_ENV=1 .venv-check/bin/python -m pytest -q
