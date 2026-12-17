"""Closed-loop latency benchmark (Python alternative to k6).

    python loadtest/bench.py --url http://localhost:8000 --concurrency 8 --seconds 20

Sends single-impression /predict calls built from real rows of the test day and
reports end-to-end client latency percentiles and throughput.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl


async def worker(client, payloads, stop_at, lat, errs, wid):
    i = wid
    while time.perf_counter() < stop_at:
        body = payloads[i % len(payloads)]
        i += 7
        t0 = time.perf_counter()
        try:
            r = await client.post("/predict", json=body)
            if r.status_code != 200:
                errs.append(r.status_code)
                continue
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
            continue
        lat.append((time.perf_counter() - t0) * 1000)


async def run(url, payloads, conc, seconds):
    import httpx
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=10) as client:
        for p in payloads[:200]:                       # warm-up
            await client.post("/predict", json=p)
        lat, errs = [], []
        t0 = time.perf_counter()
        await asyncio.gather(*[worker(client, payloads, t0 + seconds, lat, errs, w) for w in range(conc)])
        dur = time.perf_counter() - t0
    a = np.array(lat)
    return {"concurrency": conc, "requests": len(a), "errors": len(errs), "rps": round(len(a) / dur, 1),
            "p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3), "max_ms": round(float(a.max()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default=None, help="processed day parquet to sample requests from")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--out", default="reports/latency/bench.json")
    a = ap.parse_args()
    sys.path.insert(0, "src")
    from ctr.config import dataset_spec, load_config
    cfg = load_config()
    spec = dataset_spec(cfg)
    data = a.data or sorted(Path(cfg["paths"]["processed"], spec.name).glob("*.parquet"))[-1]
    payloads = pl.read_parquet(data).head(5000).select(spec.request_fields).to_dicts()
    res = [asyncio.run(run(a.url, payloads, c, a.seconds)) for c in a.concurrency]
    for r in res:
        print(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
