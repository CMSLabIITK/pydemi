"""All 54 descriptors with FFT derivatives and with 4th- and 2nd-order central differences,
for the 200 structures of the original derivative test (review point P3: absolute changes
for every descriptor, including the site descriptors and the bounded ellipticity).

    cd property_prediction/sensitivity && PYTHONPATH=~/pydemi/src WORKERS=12 python fd_variants.py
    -> results/fd_variants.csv (one row per structure and scheme)
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import pydemi

DATA = Path("/data/sai/new_charge/6000_data_aug13")
IDS = pd.read_csv(Path(__file__).resolve().parent / "ids_200_grid_fd.csv")["id"].tolist()
OUT = Path(__file__).resolve().parent / "results"
SCHEMES = {"fft": dict(derivative_backend="fft"), "fd4": dict(derivative_backend="fd", fd_order=4),
           "fd2": dict(derivative_backend="fd", fd_order=2)}


def one(s: str) -> list[dict]:
    vd = pydemi.read_chgcar(DATA / s / "CHGCAR")
    rows = []
    for k, kw in SCHEMES.items():
        t = time.time()
        rows.append({"structure": s, "scheme": k, **pydemi.featurize(vd, **kw),
                     "seconds": round(time.time() - t, 1)})
    return rows


def main() -> None:
    part = OUT / "fd_variants.jsonl"
    done = {json.loads(x)["structure"] for x in open(part)} if part.exists() else set()
    todo = [s for s in IDS if s not in done]
    print(f"{len(todo)} structures", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as pool, open(part, "a") as fh:
        for f in as_completed([pool.submit(one, s) for s in todo]):
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
            fh.flush()
    pd.DataFrame([json.loads(x) for x in open(part)]).to_csv(OUT / "fd_variants.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
