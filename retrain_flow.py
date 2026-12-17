"""Scheduled monitoring + retraining flow.

With Prefect installed (`pip install prefect`):
    python flows/retrain_flow.py --serve        # registers a daily 02:00 UTC schedule
    python flows/retrain_flow.py --day 141030   # run once now
Without Prefect the same code runs as a plain script (e.g. from cron):
    0 2 * * *  cd /opt/ctr && python flows/retrain_flow.py --day $(date -d yesterday +\\%y\\%m\\%d)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from prefect import flow, task
except ImportError:  # run without Prefect
    def task(fn=None, **_):
        return fn if fn else (lambda f: f)

    def flow(fn=None, **_):
        return fn if fn else (lambda f: f)


@task(retries=2, retry_delay_seconds=60)
def drift_task(cfg: dict, day: str) -> dict:
    from ctr.config import path
    from ctr.monitoring.drift import run_drift
    from ctr.pipelines.retrain import champion_dir
    from ctr.serving.bundle import ModelBundle
    return run_drift(cfg, ModelBundle(champion_dir(cfg), threads=0), day, path(cfg, "reports") / "drift")


@task
def retrain_task(cfg: dict, force: bool) -> dict:
    from ctr.pipelines.retrain import retrain
    return retrain(cfg, force=force)


@flow(name="ctr-daily-monitoring-and-retraining")
def daily(day: str, force_retrain: bool = False, config: str | None = None) -> dict:
    from ctr.config import load_config
    cfg = load_config(config)
    rep = drift_task(cfg, day)
    decision = retrain_task(cfg, force_retrain)
    return {"drift_max_psi": rep["max_feature_psi"], "retrain": decision}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--serve", action="store_true")
    a = ap.parse_args()
    if a.serve:
        daily.serve(name="daily-ctr", cron="0 2 * * *")
    else:
        print(daily(a.day, a.force))
