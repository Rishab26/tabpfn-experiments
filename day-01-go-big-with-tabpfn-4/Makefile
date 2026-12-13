PY := .venv/bin/python -W ignore
SRC := src

.PHONY: all setup data flights backblaze estimate baselines baselines-local tabpfn report

## One command: data -> all runs -> plots + README tables. Resumable.
all: data baselines tabpfn report

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

data: flights backblaze

flights: data/flights/test.parquet
data/flights/test.parquet:
	cd $(SRC) && ../$(PY) flights.py

backblaze: data/backblaze/test.parquet
data/backblaze/test.parquet:
	mkdir -p data/backblaze/zips
	for q in Q3_2025 Q4_2025 Q1_2026 Q2_2026 Q3_2026; do \
	  [ -f data/backblaze/zips/data_$$q.zip.done ] || \
	  { curl -sSfL -o data/backblaze/zips/data_$$q.zip \
	      https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_$$q.zip && \
	    touch data/backblaze/zips/data_$$q.zip.done; } ; done
	cd $(SRC) && ../$(PY) backblaze.py all

## Price every planned TabPFN API call (spends nothing).
estimate:
	cd $(SRC) && ../$(PY) run.py --models v4 v3.5 --estimate

## LightGBM on Modal (one 16-core container per run, in parallel).
baselines:
	cd $(SRC) && ../.venv/bin/modal run modal_lgbm.py

## Same runs on the local CPU instead (no Modal account needed).
baselines-local:
	cd $(SRC) && ../$(PY) run.py --models lgbm

tabpfn:
	cd $(SRC) && ../$(PY) run.py --models v4 v3.5

report:
	cd $(SRC) && ../$(PY) report.py && ../$(PY) metrics_extra.py && ../$(PY) significance.py
