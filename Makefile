PY ?= python
export PYTHONPATH := src
export MLFLOW_DISABLE_TELEMETRY := true
CTR := $(PY) -m ctr
LIVE_DAY ?= 141030
PREV_DAY ?= 141029

.PHONY: help install synth data prepare eda train serve replay drift retrain bidsim explain bench k6 test mlflow-ui link-live demo clean

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

install: ## install dependencies
	$(PY) -m pip install -r requirements.txt

synth: ## 2M synthetic rows in Avazu format (no Kaggle download needed)
	$(CTR) synth --rows 2000000

data: ## download the real Avazu data (needs Kaggle API credentials)
	bash scripts/download_data.sh avazu

prepare: ## raw CSV -> per-day Parquet
	$(CTR) prepare

eda: ## EDA plots and summary table in reports/eda
	$(CTR) eda

train: ## train LR, LightGBM, DeepFM, DCN-v2; calibrate; export ONNX; register in MLflow
	$(CTR) train --models lr lgbm deepfm dcnv2

serve: ## start the API on :8000 using the registry champion bundle
	$(CTR) serve --port 8000

replay: ## send a day of traffic through the running API (+ delayed click labels)
	$(CTR) replay --day $(PREV_DAY) --n 20000
	$(CTR) replay --day $(LIVE_DAY) --n 20000

drift: ## daily drift report for LIVE_DAY
	$(CTR) drift --day $(LIVE_DAY)

retrain: ## drift-triggered retrain with champion/challenger gate
	$(CTR) retrain

bidsim: ## offline bidding simulation comparing all models
	$(CTR) bidsim

explain: ## SHAP feature importance for LightGBM
	$(CTR) explain

bench: ## latency benchmark against the running API
	$(PY) loadtest/bench.py --concurrency 1 4 16 --seconds 15

k6: ## k6 load test (p99 < 10 ms threshold)
	$(PY) loadtest/make_k6_payloads.py && k6 run loadtest/k6_predict.js

test: ## unit + integration tests
	$(PY) -m pytest -q

mlflow-ui: ## MLflow UI on :5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

link-live: ## copy the champion bundle to artifacts/live (used by docker compose)
	rm -rf artifacts/live && cp -r $$(cat artifacts/bundles/latest_champion.txt) artifacts/live

demo: synth prepare eda train ## full offline pipeline on synthetic data

clean:
	rm -rf data/processed data/features artifacts reports logs mlflow.db mlartifacts
