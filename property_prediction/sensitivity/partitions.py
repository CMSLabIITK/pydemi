"""All 54 descriptors under the two atom partitions (nearest, Becke) for the 300
structures of the earlier partition test, and how far each descriptor moves from its
nearest-atom value (SI, partition paragraph).

    cd property_prediction/sensitivity && PYTHONPATH=~/pydemi/src WORKERS=12 python partitions.py
    -> results/partitions.csv (one row per structure and partition),
       results/partitions_summary.csv (descriptor, partition, n, median, p95, spearman)

median, p95: of |a - b| / max(|a|, |b|) against the nearest-atom value; descriptors that do
not change under any partition (max < 1e-9) are left out of the summary.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import pydemi

DATA = Path("/data/sai/new_charge/6000_data_aug13")
IDS = pd.read_csv(Path(__file__).resolve().parent / "ids_300_partition.csv")["id"].tolist()
OUT = Path(__file__).resolve().parent / "results"
SCHEMES = ("nearest", "becke")


def one(s: str) -> list[dict]:
    vd = pydemi.read_chgcar(DATA / s / "CHGCAR")
    rows = []
    for p in SCHEMES:
        t = time.time()
        rows.append({"structure": s, "partition": p, **pydemi.featurize(vd, partition=p),
                     "seconds": round(time.time() - t, 1)})
    return rows


def summary(df: pd.DataFrame) -> pd.DataFrame:
    names = list(pydemi.descriptor_names())
    tabs = {p: g.set_index("structure")[names].astype(float) for p, g in df.groupby("partition")}
    ref = tabs["nearest"]
    rows = []
    for n in names:
        for p in SCHEMES[1:]:
            v = tabs[p][n].reindex(ref.index)
            ok = np.isfinite(ref[n]) & np.isfinite(v)
            rel = ((v - ref[n]).abs() / np.maximum(np.maximum(v.abs(), ref[n].abs()), 1e-12))[ok]
            if len(rel) == 0 or rel.max() < 1e-9:
                continue
            rows.append({"descriptor": n, "partition": p, "n": int(ok.sum()), "median": rel.median(),
                         "p95": rel.quantile(0.95), "spearman": ref[n][ok].rank().corr(v[ok].rank())})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    part = OUT / "partitions.jsonl"
    done = {json.loads(x)["structure"] for x in open(part)} if part.exists() else set()
    todo = [s for s in IDS if s not in done]
    print(f"{len(todo)} structures", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as pool, open(part, "a") as fh:
        for f in as_completed([pool.submit(one, s) for s in todo]):
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
            fh.flush()
    df = pd.DataFrame([json.loads(x) for x in open(part)])
    df.to_csv(OUT / "partitions.csv", index=False)
    s = summary(df)
    s.to_csv(OUT / "partitions_summary.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 300):
        print(s.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"{df.structure.nunique()} structures; {len(pydemi.descriptor_names()) - s.descriptor.nunique()} descriptors "
          "independent of the partition", flush=True)


if __name__ == "__main__":
    main()
