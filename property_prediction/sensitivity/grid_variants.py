"""All 54 descriptors on a Fourier-coarsened copy of each density (80 % of the points per
axis), for the 200 structures of fd_variants.py, so that the grid and derivative tests of
review point P3 use the same structures. The full-grid values are the "fft" rows of
fd_variants.csv.

    cd property_prediction/sensitivity && PYTHONPATH=~/pydemi/src WORKERS=12 python grid_variants.py
    -> results/grid_variants.csv (one row per structure)
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import pydemi
from pydemi.validate.convergence import _resampled
from fd_variants import DATA, IDS, OUT

SCALE = 0.8


def one(s: str) -> dict:
    vd = pydemi.read_chgcar(DATA / s / "CHGCAR")
    t = time.time()
    coarse = _resampled(vd, [max(4, int(round(n * SCALE))) for n in vd.shape])
    return {"structure": s, "scheme": f"x{SCALE:g}", **pydemi.featurize(coarse),
            "seconds": round(time.time() - t, 1)}


def main() -> None:
    part = OUT / "grid_variants.jsonl"
    done = {json.loads(x)["structure"] for x in open(part)} if part.exists() else set()
    todo = [s for s in IDS if s not in done]
    print(f"{len(todo)} structures", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as pool, open(part, "a") as fh:
        for f in as_completed([pool.submit(one, s) for s in todo]):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
    pd.DataFrame([json.loads(x) for x in open(part)]).to_csv(OUT / "grid_variants.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
