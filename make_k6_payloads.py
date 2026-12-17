"""Write loadtest/payloads.json (real request bodies from the newest day) for k6."""
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, "src")
from ctr.config import dataset_spec, load_config  # noqa: E402

cfg = load_config()
spec = dataset_spec(cfg)
f = sorted(Path(cfg["paths"]["processed"], spec.name).glob("*.parquet"))[-1]
rows = pl.read_parquet(f).head(2000).select(spec.request_fields).to_dicts()
Path("loadtest/payloads.json").write_text(json.dumps(rows))
print(f"wrote {len(rows)} payloads from {f}")
