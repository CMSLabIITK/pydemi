"""Update results/partitions.* for pydemi 0.4.0, where the six f_bond site descriptors use the
cells of the sphere rule under every partition (before, under Becke they used Becke weights).

Under Becke, the f_bond site values are now by construction those of the nearest partition, and
nothing else changes. This copies them into the Becke rows, then recomputes a random sample of
structures under Becke with the current code and requires exact equality of all 54 descriptors.

    cd property_prediction/sensitivity && PYTHONPATH=~/pydemi/src python partitions_fbond.py
"""

from __future__ import annotations

import json
import random
import shutil

import numpy as np
import pandas as pd

import pydemi
from partitions import DATA, OUT, summary

FB = [n for n in pydemi.descriptor_names() if n.startswith("f_bond_")]


def main() -> None:
    part = OUT / "partitions.jsonl"
    rows = [json.loads(x) for x in open(part)]
    near = {r["structure"]: r for r in rows if r["partition"] == "nearest"}
    for r in rows:
        if r["partition"] == "becke":
            for n in FB:
                r[n] = near[r["structure"]][n]
    becke = {r["structure"]: r for r in rows if r["partition"] == "becke"}
    quick = sorted(s for s, r in becke.items() if r["seconds"] < 60)
    sample = random.Random(7).sample(quick, 10)
    for s in sample:
        f = pydemi.featurize(pydemi.read_chgcar(DATA / s / "CHGCAR"), partition="becke")
        bad = [n for n in f if not (f[n] == becke[s][n] or (np.isnan(f[n]) and np.isnan(becke[s][n])))]
        assert not bad, (s, bad)
        print(f"{s}: all {len(f)} descriptors equal", flush=True)
    shutil.copy(part, OUT / "partitions_before_fbond.jsonl")
    with open(part, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partitions.csv", index=False)
    s = summary(df)
    s.to_csv(OUT / "partitions_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"{df.structure.nunique()} structures; "
          f"{len(pydemi.descriptor_names()) - s.descriptor.nunique()} descriptors independent of the partition")


if __name__ == "__main__":
    main()
