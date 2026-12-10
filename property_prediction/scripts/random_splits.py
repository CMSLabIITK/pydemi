"""Test scores of the LightGBM models of Table 3 over repeated random splits.

The score on one test set depends on which materials happen to be in it. This script repeats the
protocol of train.py on REPEATS random splits of the 6,059 structures with the sizes of the density
split (605 test, 546 validation, the rest training): for each split and property, LightGBM with the
tuned parameters of the study (kept fixed, not tuned again) is trained with every seed and early
stopping on the validation set, and scored on the test set (R^2 and MAE, or ROC-AUC for the two
classifications), mean over the seeds as in train.py. The summary gives the mean and standard
deviation over the splits and the rank of the score of the density split among them.

FS=desc (default) uses the 54 descriptors and the parameters of results/study_v2; FS=top10 the ten
descriptors of each property and the parameters of results/study_v2_top10.

    python scripts/random_splits.py              # after train.py
    FS=top10 python scripts/random_splits.py     # after train_top10.py
    (ONLY=... reruns those targets and keeps the others)
-> results/study_v2_random[_top10]/scores.csv (one row per split and property), summary.csv
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402

REPEATS = int(os.environ.get("REPEATS", "40"))
WORKERS = int(os.environ.get("WORKERS", "32"))
FS = os.environ.get("FS", "desc")
if FS not in ("desc", "top10"):
    raise SystemExit(f"FS must be desc or top10, got {FS!r}")
MODELS = train.ROOT / ("results/study_v2" if FS == "desc" else "results/study_v2_top10")
OUT = train.ROOT / os.environ.get("RANDOUT", "results/study_v2_random" + ("" if FS == "desc" else "_top10"))


def score(t: str, split: str, test: np.ndarray, val: np.ndarray, d: pd.DataFrame, feats: list[str],
          meta: pd.DataFrame) -> dict:
    """Mean over the seeds of the test score of LightGBM for target t on one split."""
    label, symbol, group, how, floor = train.TARGETS[t]
    cls = meta.at[t, "task"] == "classification"
    tuned = json.loads((MODELS / "jobs" / f"{t}__{FS}.json").read_text())["models"]["lgbm"]["params"]
    X = d[feats].to_numpy(float)
    y = d[t].to_numpy(float)
    ok = ~np.isnan(y)
    tr, va, te = ok & ~test & ~val, ok & val, ok & test
    z = y if cls else train.forward(y, how)
    base = {"objective": "binary" if cls else "regression", "metric": "binary_logloss" if cls else "l2",
            "num_threads": 2, "verbose": -1, "feature_pre_filter": False, "bagging_freq": 1, **tuned}
    s, mae = [], []
    for seed in train.SEEDS:
        dtr = lgb.Dataset(X[tr], z[tr], params={"feature_pre_filter": False})
        m = lgb.train(dict(base, seed=seed), dtr, num_boost_round=train.MAX_ROUNDS,
                      valid_sets=[lgb.Dataset(X[va], z[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(train.PATIENCE, verbose=False)])
        p = m.predict(X[te], num_iteration=m.best_iteration)
        if cls:
            s.append(roc_auc_score(y[te], p))
            continue
        p = train.back(p, how)
        p = np.maximum(p, floor) if floor is not None else p
        s.append(r2_score(y[te], p))
        mae.append(mean_absolute_error(y[te], p))
    return {"target": t, "split": split, "n_test": int(te.sum()), "score": float(np.mean(s)),
            "mae": float(np.mean(mae)) if mae else np.nan}


def main() -> None:
    if train.SPLIT != "density":
        raise SystemExit("random_splits.py needs SPLIT=density (the default)")
    OUT.mkdir(parents=True, exist_ok=True)
    d, sets, meta = train.load()
    top = json.loads((train.ROOT / "results/study_v2_top10/top10.json").read_text()) if FS == "top10" else {}
    n_test, n_val = int((d.split == "test").sum()), int((d.split == "val").sum())
    splits = {"density": ((d.split == "test").to_numpy(), (d.split == "val").to_numpy())}
    rng = np.random.default_rng(0)
    for i in range(REPEATS):
        order = rng.permutation(len(d))
        te, va = np.zeros(len(d), bool), np.zeros(len(d), bool)
        te[order[:n_test]] = True
        va[order[n_test:n_test + n_val]] = True
        splits[f"random{i:02d}"] = (te, va)
    targets = [t for t in train.PROPS if not train.ONLY or t in train.ONLY]
    feats = {t: (top[t]["features"] if FS == "top10" else sets["desc"]) for t in targets}
    cols = sorted({f for v in feats.values() for f in v} | set(targets))
    dd = d[cols]
    rows = Parallel(n_jobs=WORKERS, verbose=5)(
        delayed(score)(t, k, te, va, dd, feats[t], meta) for t in targets for k, (te, va) in splits.items())
    s = pd.DataFrame(rows)
    if train.ONLY and (OUT / "scores.csv").exists():          # rerun of some targets: keep the others
        old = pd.read_csv(OUT / "scores.csv")
        s = pd.concat([old[~old.target.isin(targets)], s])
        targets = [t for t in train.PROPS if t in set(s.target)]
    s.to_csv(OUT / "scores.csv", index=False)
    summ = []
    for t in targets:
        g = s[s.target == t]
        r = g[g.split != "density"]
        dv = float(g[g.split == "density"].score.iloc[0])
        summ.append({"target": t, "task": meta.at[t, "task"], "repeats": len(r), "mean": r.score.mean(),
                     "std": r.score.std(ddof=1), "min": r.score.min(), "max": r.score.max(),
                     "mae_mean": r.mae.mean(), "mae_std": r.mae.std(ddof=1), "density": dv,
                     "density_below": int((r.score < dv).sum())})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
