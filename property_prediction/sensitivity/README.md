# Sensitivity of the 54 descriptors (kept for reviewers, not in the paper)

On 2026-12-14 the PI decided to remove the sensitivity analysis from the paper (main text
and SI): fewer numbers mean fewer questions. All of the work is kept here so that it can
go back into the paper, or into a response to a referee, right away.

## What was measured (pydemi 0.4.0, 54 descriptors)

| Test | Script | Structures | Reference |
|---|---|---|---|
| Grid Fourier-coarsened to 80 % per axis (~51 % of the points) | `grid_variants.py` | 200 (`ids_200_grid_fd.csv`) | FFT, full grid |
| Derivatives: 4th- and 2nd-order central differences | `fd_variants.py` | same 200 | FFT |
| Bounded ellipticity under FD (old check) | `ellip_fd.py` | same 200 | FFT |
| Partition: Becke cells | `partitions.py`, `partitions_fbond.py` | 300 (`ids_300_partition.csv`) | nearest atom |
| Summary (relative, absolute in SD units, Spearman) | `table.py` | | |

The FFT rows of `results/fd_variants.jsonl` equal `../data/dataset.csv` (0.4.0) to 1e-6 for
all 54 descriptors on all 200 structures (checked 2026-12-14), so the results are current.

## Main results (results/stability_table.csv, results/partitions_summary.csv)

- Grid: median change < 1 % for 45/54. 46/54 change < 0.1 SD in 95 % of the structures and
  keep rho_s >= 0.95. The 8 grid-sensitive ones: `n_max`, `n_min`, `n_NNM`, `Q_NNM`,
  the three `*_within_element_var` (rho_s ~ 0.82), `f_bond_site_range` (0.11 SD).
  Compare these only between densities computed with the same plane-wave cutoff.
- FD4: all 54 pass. FD2: 52 pass (not `ellip_bond_bounded_avg`, 0.15 SD;
  `T_eigenvalues_t2`, rho_s 0.90).
- Becke vs nearest: only the 12 m1/zeta site descriptors change (by definition); site std
  rho_s 0.99 (m1) / 0.98 (zeta); within-element variances rho_s 0.77 / 0.76;
  `zeta_site_min` 0.88. f_bond site descriptors use the sphere cells under every partition.
- Not offered (old checks): saddle-point counts changed 17-20 % on the coarser grid;
  gradient-expansion kinetic-energy terms 20-25 %; bounded ellipticity 0.23 % (grid),
  0.18 % (FD4), 0.84 % (FD2).

Caveat a referee may raise: Fourier coarsening tests the grid resolution, not a lower
ENCUT (which changes the density itself).

## The paper text as it was

`paper_removed_2026-12-14/` holds `main_before.tex`, `SI_before.tex` (full text with the
sensitivity paragraph of Section 3, SI Section S2, Fig. S1 `fig_si_stability.*` and
Table S1 with all columns, `tab_si_descriptors.tex`). To restore, copy the paragraphs back;
the old full Table S1 generator is saved as
`paper_removed_2026-12-14/tab_si_descriptors_full_generator.py` (paper/analysis is not in
git; it also reads `paper/analysis/out/stability.csv`, copied here as
`stability_old_pipeline.csv`) and the figure is `fig_si_stability()` in
`paper/analysis/figures.py`.

`results_v1/` is the earlier run (55 descriptors, before the sphere rule): superseded.

## Rerun

    cd property_prediction/sensitivity
    PYTHONPATH=~/pydemi/src WORKERS=12 python fd_variants.py
    PYTHONPATH=~/pydemi/src WORKERS=12 python grid_variants.py
    PYTHONPATH=~/pydemi/src WORKERS=12 python partitions.py
    python table.py

Run on the bsomnath server (the main server is busy with DFT).
