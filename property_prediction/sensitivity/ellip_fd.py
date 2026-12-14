"""Review point P4: grid and derivative sensitivity of the bond ellipticity in its three forms
(the paper's bounded bond-shell mean, the unbounded bond-shell mean and median, the
ellipticity at the bond critical points) for the 200 structures of the P3 test.

  fft, fd4, fd2  the bond-shell statistics with each derivative scheme (the BCP values come
                 from the exact Fourier interpolant and do not depend on the scheme)
  x0.8           everything on the Fourier-coarsened grid (80 % of the points per axis)

    cd property_prediction && PYTHONPATH=~/pydemi/src:shells/scripts WORKERS=12 \
        python sensitivity/ellip_fd.py
    -> sensitivity/results/ellip_fd.jsonl (one row per structure and scheme)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import pydemi
from pydemi.descriptors.registry import make_options
from pydemi.validate.convergence import _resampled

from ellipticity import stats, voxels

DATA = Path("/data/sai/new_charge/6000_data_aug13")
IDS = pd.read_csv(Path(__file__).resolve().parent / "ids_200_grid_fd.csv")["id"].tolist()
OUT = Path(__file__).resolve().parent / "results"
RADII = Path(__file__).resolve().parents[1] / "shells/results/radii.jsonl"
SCHEMES = {"fd4": dict(derivative_backend="fd", fd_order=4), "fd2": dict(derivative_backend="fd", fd_order=2)}


def one(s: str, tmin: list) -> list[dict]:
    vd = pydemi.read_chgcar(DATA / s / "CHGCAR")
    rows = [{"structure": s, "scheme": "fft", **stats(vd, np.array(tmin), per_bond=False)}]
    for k, kw in SCHEMES.items():
        rows.append({"structure": s, "scheme": k, **voxels(vd.with_options(make_options(None, **kw)))})
    coarse = _resampled(vd, [max(4, int(round(n * 0.8))) for n in vd.shape])
    rows.append({"structure": s, "scheme": "x0.8", **stats(coarse, np.array(tmin), per_bond=False)})
    return rows


def main() -> None:
    tmin = {}
    for line in open(RADII):
        r = json.loads(line)
        tmin[r["structure"]] = r["tmin"]
    part = OUT / "ellip_fd.jsonl"
    done = {json.loads(x)["structure"] for x in open(part)} if part.exists() else set()
    todo = [s for s in IDS if s not in done]
    print(f"{len(todo)} structures", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as pool, open(part, "a") as fh:
        for f in as_completed([pool.submit(one, s, tmin[s]) for s in todo]):
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
