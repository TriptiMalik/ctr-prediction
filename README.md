# Click-through-rate prediction: from data to live serving

An end-to-end system that predicts the probability an ad gets clicked. It trains on ad impressions (Avazu or Criteo format), compares three model families fairly, calibrates the probabilities, and serves them behind a low-latency API. On top of that it adds bid pricing, prediction logging, drift monitoring and a champion/challenger retraining loop.

Most ML projects stop at a notebook and an accuracy number. This one deals with the constraints a real ad system has: huge sparse categorical data, class imbalance, probabilities that set prices (so calibration matters), a latency budget, and traffic that drifts.

```
raw CSV ─► Polars pipeline ─► per-day Parquet ─► time-based split ─► featurizer (hash / threshold / log counts / crosses)
                                                                         │
             ┌──────────────── LR (saga) · LightGBM · DeepFM · DCN-v2 ◄──┘
             ▼
   calibration (isotonic / Platt) ─► metrics + reliability plots ─► MLflow runs + model registry (@champion)
             ▼
   ONNX bundle ─► FastAPI (/predict, /predict/batch, /bid) ─► prediction logs (JSONL) + Prometheus /metrics
                                                                   ▼
            daily drift job (PSI per feature + prediction PSI + live AUC from delayed clicks) ─► Grafana
                                                                   ▼
            retrain trigger ─► challenger on sliding window ─► beats champion on newest holdout? ─► promote
```

## Results (this repo, as run)

These numbers come from **2,000,000 synthetic impressions in the exact Avazu schema** (`python -m ctr synth`, 10 days, 16.9% CTR). The generator plants realistic structure: long-tailed IDs, per-site/app/creative effects, user×creative and device×category latent-factor interactions, and bot-like heavy users. On day 10 it injects drift: the device mix shifts and 25% of site traffic moves to brand-new sites. The real Kaggle data drops in with one config line (see [Real data](#real-data)). Expect different absolute numbers there.

The split is by time: train on days 1–8 (1.6M rows), early-stop and calibrate on day 9, test on day 10.

| model | AUC | LogLoss (raw → cal) | NE (cal) | ECE (raw → cal) | Train | p99 in-process |
|---|---|---|---|---|---|---|
| Logistic regression (hashed) | 0.7381 | 0.3900 → 0.3899 | 0.8854 | 0.0062 → 0.0041 | 65 s | 0.08 ms |
| LightGBM | 0.7288 | 0.3938 → 0.3938 | 0.8944 | 0.0082 → 0.0069 | 42 s | 0.27 ms |
| DeepFM | 0.7442 | 0.3887 → 0.3868 | 0.8785 | 0.0219 → 0.0044 | 81 s | 0.12 ms |
| **DCN-v2 (champion)** | **0.7477** | 0.3856 → **0.3851** | **0.8746** | 0.0130 → 0.0062 | 152 s | 0.41 ms |

ONNX and native predictions match to within 4e-7 for every model. Full table: `reports/baseline/model_comparison.md`.

What the results show:
- **Deep models win because the data has feature interactions.** DeepFM and DCN-v2 learn user×creative tastes that LR can only reach through hand-made crosses. LightGBM comes last here because hashed user IDs are kept away from the trees (see [design choices](#design-choices)), so it sees users only through count features.
- **Calibration matters most for the deep models.** Uncalibrated DeepFM over-predicts by 13% on average (ECE 0.022). Isotonic regression fitted on day 9 cuts ECE 5× and improves log loss. See `reports/baseline/reliability_*.png`.
- **CTR deep models overfit after about one epoch.** Validation loss is best after epoch 1 and worse after epoch 2 (the "one-epoch phenomenon"), so early stopping uses patience 0.

**Serving latency** comes from `loadtest/bench.py`: real request bodies, one uvicorn worker, and the load generator sharing the same 2-vCPU box.

| concurrent clients | throughput | p50 | p99 |
|---|---|---|---|
| 1 | 468 req/s | 2.0 ms | **4.1 ms** |
| 4 | 886 req/s | 4.4 ms | **7.5 ms** |
| 16 | 728 req/s | 14 ms | 139 ms (saturated: queueing, not model time) |

Model time inside the handler averages 0.37 ms. The p99 < 10 ms target holds up to about 900 req/s per worker. Beyond that, add workers or replicas (`--workers N`, or more containers). `loadtest/k6_predict.js` fails the run if p99 ≥ 10 ms at 500 req/s.

**Drift monitoring.** I replayed 20k requests from day 9 and from day 10 through the live API, with delayed click labels:

| day | max feature PSI | top drifted | prediction PSI | live AUC |
|---|---|---|---|---|
| 141029 (normal) | 0.001 | — | 0.0004 | 0.742 |
| 141030 (drifted) | **0.313 (alert)** | device_type, app×device, site×device | 0.0005 | 0.751 |

The monitor caught the injected device-mix shift, and the crosses built on `device_type` lit up with it. Calendar features are excluded from alerts, because they "drift" against a one-day reference by construction.

**Retraining.** The 0.31 PSI crossed the 0.25 trigger, so a DCN-v2 challenger was trained on a sliding 7-day window ending inside day 10. Both models were then scored on day 10's last 12 hours. The challenger had NE 0.8767 against the champion's 0.8739, so **the gate kept the champion**. That's the correct call: the shift was mostly in the inputs (covariate shift), and the champion already generalized to it. A retrain is only promoted when it actually wins.

**Bidding simulation** uses bid = pCTR × value per click, a second-price auction, and the same market prices for every policy, on 200k test impressions:

| policy | clicks | cost per click | profit | ROI |
|---|---|---|---|---|
| Constant bid (average CTR) | 16,086 | 0.687 | 5,030 | 0.46 |
| Logistic regression | 20,137 | 0.530 | 9,465 | 0.89 |
| LightGBM | 20,210 | 0.544 | 9,212 | 0.84 |
| DeepFM | 20,205 | 0.522 | 9,654 | 0.92 |
| **DCN-v2** | 20,471 | 0.527 | **9,689** | 0.90 |
| DCN-v2 *uncalibrated* | 21,101 | 0.542 | 9,664 | **0.85** |

Any model nearly doubles profit over a flat bid. The uncalibrated champion over-predicts, so it overbids. It wins more impressions but pays more per click, and its ROI drops from 0.90 to 0.85. That gap is exactly why calibration gets its own step.

## Quick start

```bash
pip install -r requirements.txt
make demo          # synth 2M rows -> prepare -> EDA -> train 4 models (≈10 min on 2 CPUs)
make serve         # API on :8000  (docs at http://localhost:8000/docs)
# in another shell
make replay        # day 9 and day 10 through the API, with delayed click labels
make drift         # PSI report -> reports/drift/141030.html
make retrain       # drift-triggered champion/challenger
make bidsim explain bench
make test          # 13 tests: featurizer parity, metrics, API, shadow mode, drift job
make mlflow-ui     # runs, metrics, plots, registry with the @champion alias
```

Everything is also available as `python -m ctr <command>` (`-h` for options).

### Example requests

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "hour":"14103014","C1":"1005","banner_pos":"0","site_id":"1fbe01fe","site_domain":"f3845767",
  "site_category":"28905ebd","app_id":"ecad2386","app_domain":"7801e8d9","app_category":"07d7df22",
  "device_id":"a99f214a","device_ip":"ddd2926e","device_model":"44956a24","device_type":"1",
  "device_conn_type":"2","C14":"15706","C15":"320","C16":"50","C17":"1722","C18":"0","C19":"35",
  "C20":"-1","C21":"79"}'
# example response: {"request_id":"…","ctr":0.0987,"model_version":"dcnv2-e4e35125","latency_ms":0.41}

POST /predict/batch  {"requests":[{…}, …]}                       # up to 1000 rows
POST /bid            {"features":{…},"value_per_click":0.8,"floor_cpm":50}
# {"ctr":0.0987,"bid_per_impression":0.0790,"bid_cpm":78.98,"will_bid":true,…}
```

Input validation rejects unknown fields, missing fields, a malformed `hour`, and oversized batches (HTTP 422).

## Repository map

| path | what it does |
|---|---|
| `configs/config.yaml` | one config for data, features, models, serving, monitoring, retraining, bidding |
| `src/ctr/data/pipeline.py` | streams raw CSV with Polars into per-day Parquet; time-ordered split helpers |
| `src/ctr/data/synth.py` | synthetic Avazu/Criteo-format generator with a planted click model and drift |
| `src/ctr/features/featurizer.py` | hashing, frequency thresholds, log counts, crosses; one Polars path and one per-request path, tested for exact parity |
| `src/ctr/models/` | LR (sklearn saga, re-expressed in torch for ONNX), LightGBM, DeepFM, DCN-v2; ONNX export |
| `src/ctr/evaluation/` | AUC, log loss, normalized entropy, ECE, reliability diagrams |
| `src/ctr/calibration.py` | isotonic / Platt as JSON (numpy-only at serve time), negative-downsampling correction |
| `src/ctr/pipelines/train.py` | trains, calibrates, logs to MLflow, exports bundles, registers, sets `@champion` |
| `src/ctr/serving/` | model bundle loader and FastAPI app (validation, batch, bid, shadow model, logging, Prometheus) |
| `src/ctr/monitoring/drift.py` | reference profiles, PSI, live metrics from delayed labels, HTML report |
| `src/ctr/pipelines/retrain.py`, `flows/retrain_flow.py` | drift trigger, sliding-window challenger, promotion gate; Prefect flow or cron |
| `src/ctr/bidding/simulate.py` | offline auction simulation and model A/B |
| `src/ctr/explain.py` | TreeSHAP for LightGBM (`reports/explain/`) |
| `notebooks/01_eda.ipynb` | executed EDA notebook (rebuilt by `notebooks/make_eda_notebook.py`) |
| `docker/`, `docker-compose.yml`, `monitoring/` | API image, MLflow, Prometheus, provisioned Grafana dashboard |
| `loadtest/` | k6 script with a p99 threshold, Python async benchmark |
| `tests/` | pytest suite |

## Design choices

- **Time-based split, never random.** Train on earlier hours, test on later ones. A random split leaks the future and overstates AUC.
- **Feature engineering.** Values seen fewer than `min_count` times in training go to an out-of-vocabulary bucket. `device_id` and `device_ip` (hundreds of thousands of values) use the hashing trick. Six cross features are always hashed. `log1p` of training frequency turns long-tailed IDs into a dense "activity" signal.
- **No training/serving skew.** The featurizer has a vectorised Polars path for training and a pure-Python path (about 16 µs per record) for requests. A test asserts they agree exactly.
- **One ONNX interface.** Every neural model takes local slot ids plus numerics and carries its offsets inside the graph. LR is trained in sklearn, then copied into a torch module so it exports the same way.
- **LightGBM** gets the thresholded categoricals plus count features, not the 262k-bucket hashed IDs, which add noise and cost to trees. It does export to ONNX (matching native to 2e-7). The converter expands categorical splits into deep chains of nodes, though, which makes ONNX about 6× slower per row than LightGBM's own predictor. So serving defaults to native, and `CTR_LGBM_RUNTIME=onnx` switches. This is a measured trade-off, not a guess.
- **Class imbalance.** No class weighting, because reweighting distorts probabilities and bids depend on them. For the full datasets, set `training.neg_sample_rate` (for example 0.25). Predictions are then corrected with `p / (p + (1 − p)/rate)` before calibration.
- **Calibration** is fitted on the validation day, which is also used for early stopping. That's slightly optimistic, and the honest fix at scale is a separate calibration slice.
- **Registry.** Each run logs a "models from code" pyfunc (`src/ctr/mlflow_model.py`) wrapping the bundle. The API can load `models:/ctr-model@champion` directly: `python -m ctr serve --model models:/ctr-model@champion`.
- **Shadow deployment.** `--shadow <bundle>` scores a challenger in the logging thread, off the request path. Its predictions go to the log and the `ctr_shadow_abs_diff` histogram without affecting responses.

## Real data

1. Download with `bash scripts/download_data.sh avazu` (needs the Kaggle API and accepted competition rules). The script points `paths.raw` at `data/raw/avazu/train.gz`, which is decompressed on first use.
2. On a laptop, set `sample_frac: 0.05` (about 2M rows). The sample uses a hash of `id`, so it's deterministic and preserves time.
3. On full data (40M rows), use Colab, Kaggle or Databricks, set `neg_sample_rate: 0.25`, and run `make prepare eda train`. Preparing and featurizing stream one day at a time.
4. For Criteo, set `dataset: criteo` and `paths.raw: data/raw/criteo/train.txt`. Rows are assigned to 7 days by file order, and the I1–I13 counts are log-transformed.

Published Avazu baselines put LR log loss around 0.39–0.40 and AUC around 0.76, with DeepFM/DCN-class models a few thousandths of log loss better. Treat that as the yardstick for your real-data run.

## Docker

```bash
make train link-live          # copies the champion bundle to artifacts/live
docker compose up --build     # api :8000 · mlflow :5000 · prometheus :9090 · grafana :3000 (admin/admin)
```

The Grafana "CTR service" dashboard is provisioned automatically. It shows throughput, p50/p99 latency against the 10 ms line, mean predicted CTR, per-feature PSI, prediction PSI, live AUC, error rate and shadow-model divergence. The compose files were written for this project but not run in the build environment.

## Not built (yet)

- **Feast feature store.** The featurizer JSON currently plays that role. With Feast, the count tables would come from an online store.
- **Distillation** of DCN-v2 into a small student model.
- **Real-time features** such as per-user counts in the last hour.
