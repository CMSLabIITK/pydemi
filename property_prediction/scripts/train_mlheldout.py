"""Property models applied to the descriptors of the DFT and of the predicted densities (Fig. 5).

The test set of the property models (train.py, SPLIT=density) is the 605 test structures of the
density model, so the models of results/study_v2, the ones of Table 3, have seen none of these
structures, and neither has the density model. This script applies the LightGBM models of every
seed to the descriptors of the DFT densities and of the ChargE3Net-predicted densities
(data/descriptors_chargE3net_test605.csv, in the data files of the paper) of the 605. The scores
are, as in Table 3, the mean over the five seeds of the score of each seed; the DFT route
therefore reproduces Table 3. The predictions written are the mean over the seeds.

    python scripts/train_mlheldout.py      # after train.py
-> results/study_v2_mlheldout/predictions.csv, summary.csv
"""

from __future__ import annotations

import gzip
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402
from train import back  # noqa: E402

if train.SPLIT != "density":
    raise SystemExit("train_mlheldout.py needs SPLIT=density (the default)")
ML = train.DENSITY_TEST
MODELS = train.ROOT / os.environ.get("MODELS", "results/study_v2")
OUT = train.ROOT / os.environ.get("MLOUT", "results/study_v2_mlheldout")
TARGETS = [t for t in train.PROPS if not train.ONLY or t in train.ONLY]


def predict(t: str, X: np.ndarray, cls: bool, how, floor) -> list[np.ndarray]:
    """Prediction of each seed's model, in the target's units (classes: probability)."""
    out = []
    for s in train.SEEDS:
        with gzip.open(MODELS / "models" / f"{t}__desc__s{s}.txt.gz", "rt") as fh:
            m = lgb.Booster(model_str=fh.read())
        p = m.predict(X)
        if not cls:
            p = back(p, how)
            p = np.maximum(p, floor) if floor is not None else p
        out.append(p)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, sets, meta = train.load()
    ml = pd.read_csv(ML).set_index("structure")
    feats = sets["desc"]
    rows, summ = [], []
    for t in TARGETS:
        label, symbol, group, how, floor = train.TARGETS[t]
        cls = meta.at[t, "task"] == "classification"
        test = d[(d.split == "test") & d[t].notna()]
        y = test[t].to_numpy(float)
        P = {"dft": predict(t, test[feats].to_numpy(float), cls, how, floor),
             "ml": predict(t, ml.loc[test.structure, feats].to_numpy(float), cls, how, floor)}
        mean = {k: np.mean(v, axis=0) for k, v in P.items()}
        for i, st in enumerate(test.structure):
            rows.append({"structure": st, "target": t, "true": y[i], "dft_desc": mean["dft"][i],
                         "ml_desc": mean["ml"][i]})
        r = {"target": t, "n_test": len(y), "n_train": int(((d.split == "train") & d[t].notna()).sum())}
        if cls:
            r.update(dft_auc=np.mean([roc_auc_score(y, p) for p in P["dft"]]),
                     ml_auc=np.mean([roc_auc_score(y, p) for p in P["ml"]]),
                     same_class=float(np.mean((mean["dft"] >= 0.5) == (mean["ml"] >= 0.5))))
        else:
            r.update(dft_r2=np.mean([r2_score(y, p) for p in P["dft"]]),
                     ml_r2=np.mean([r2_score(y, p) for p in P["ml"]]),
                     dft_mae=np.mean([mean_absolute_error(y, p) for p in P["dft"]]),
                     ml_mae=np.mean([mean_absolute_error(y, p) for p in P["ml"]]),
                     agree_r2=r2_score(mean["dft"], mean["ml"]))
        summ.append(r)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
