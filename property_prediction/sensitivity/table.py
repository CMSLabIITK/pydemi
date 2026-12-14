"""Review point P3: change of every descriptor under a coarser grid and under finite-difference
derivatives, as a relative change and in units of the descriptor's spread over the dataset.

    cd property_prediction/sensitivity && PYTHONPATH=~/pydemi/src python table.py
    -> results/stability_table.csv, results/stability_table.tex, printed summary

For each descriptor and test (grid 80 %, FD4, FD2, each against the FFT value on the full grid)
over the same 200 structures:
  rel     median of |a - b| / max(|a|, |b|), as in the paper (pairs of zeros left out)
  sd50    median of |dx| / SD,  SD = standard deviation over the 6,059 structures
  sd95    95th percentile of |dx| / SD
  rho_s   Spearman correlation between the two sets of values
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pydemi.descriptors.registry import REGISTRY

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DATASET = HERE.parent / "data/dataset.csv"
TESTS = {"grid": "x0.8", "fd4": "fd4", "fd2": "fd2"}


def load() -> tuple[dict[str, pd.DataFrame], list[str]]:
    fd = pd.read_json(RES / "fd_variants.jsonl", lines=True)
    grid = pd.read_json(RES / "grid_variants.jsonl", lines=True)
    allv = pd.concat([fd, grid], ignore_index=True)
    names = [c for c in fd.columns if c not in ("structure", "scheme", "seconds")]
    tabs = {k: g.set_index("structure")[names] for k, g in allv.groupby("scheme")}
    common = sorted(set.intersection(*(set(t.index) for t in tabs.values())))
    tabs = {k: t.loc[common] for k, t in tabs.items()}
    return tabs, names


def summarize(tabs: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    sd = pd.read_csv(DATASET)[names].std()
    ref = tabs["fft"]
    rows = []
    for n in names:
        r = {"descriptor": n, "domain": REGISTRY[n].domain, "SD": sd[n]}
        for test, scheme in TESTS.items():
            x, y = ref[n], tabs[scheme][n]
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            d = (y - x).abs()
            nz = ~((x == 0) & (y == 0))
            r[f"{test}_rel"] = float((d[nz] / np.maximum(x[nz].abs(), y[nz].abs())).median()) if nz.any() else 0.0
            r[f"{test}_sd50"] = float((d / sd[n]).median())
            r[f"{test}_sd95"] = float((d / sd[n]).quantile(0.95))
            r[f"{test}_rho_s"] = float(x.rank().corr(y.rank())) if x.nunique() > 1 else np.nan
        r["n"] = int(ok.sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("descriptor")


def latex(s: pd.DataFrame) -> str:
    def pct(v: float) -> str:
        return "0" if v == 0 else (f"{100 * v:.2g}" if v >= 1e-4 else "$<$0.01")

    def sdv(v: float) -> str:
        return "0" if v == 0 else (f"{v:.3f}" if v >= 1e-3 else "$<$0.001")

    lines = []
    for n, r in s.iterrows():
        cells = []
        for t in TESTS:
            cells += [pct(r[f"{t}_rel"]), sdv(r[f"{t}_sd50"]), sdv(r[f"{t}_sd95"])]
        lines.append(f"\\texttt{{{n.replace('_', chr(92) + '_')}}} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    tabs, names = load()
    s = summarize(tabs, names)
    s.to_csv(RES / "stability_table.csv")
    (RES / "stability_table.tex").write_text(latex(s))
    n = len(next(iter(tabs.values())))
    print(f"{n} structures, {len(s)} descriptors")
    for t in TESTS:
        rel, m, p = s[f"{t}_rel"], s[f"{t}_sd50"], s[f"{t}_sd95"]
        print(f"{t:5s} rel <1%: {(rel < 0.01).sum()}, 1-5%: {((rel >= 0.01) & (rel < 0.05)).sum()}, "
              f">=5%: {(rel >= 0.05).sum()} | sd50 max {m.max():.4f} ({m.idxmax()}) | "
              f"sd95 max {p.max():.3f} ({p.idxmax()}), >0.1: {(p > 0.1).sum()} | "
              f"min rho_s {s[f'{t}_rho_s'].min():.4f} ({s[f'{t}_rho_s'].idxmin()})")
    cols = [f"{t}_{k}" for t in TESTS for k in ("rel", "sd50", "sd95", "rho_s")]
    with pd.option_context("display.max_rows", 100, "display.width", 250):
        print(s[cols].to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
