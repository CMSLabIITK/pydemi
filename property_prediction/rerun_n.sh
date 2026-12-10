#!/bin/bash
# Refractive index only for a PBE gap >= 0.5 eV (2026-12-09, was 0.1 eV): rebuild the targets and
# rerun every step that involves the refractive index; the other properties are unchanged.
#   nohup ./rerun_n.sh > logs_v3/rerun_n.log 2>&1 &
set -u
cd ~/pydemi/property_prediction
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$HOME/pydemi/src
PY=~/miniconda3/envs/pydemi/bin/python
L=logs_v3
say() { echo "$(date '+%F %T') $*"; }
T=refractive_index
$PY scripts/build_tables.py > $L/build_tables_n.log 2>&1; say "targets (exit $?): $(grep -i refractive $L/build_tables_n.log | tail -1)"
rm -f results/study_v2/jobs/${T}__desc.json results/study_v2/models/${T}__desc__s*.txt.gz
ONLY=$T OUT=results/study_v2 WORKERS=1 THREADS=16 $PY scripts/train.py > $L/train_n.log 2>&1; say "study (exit $?)"
$PY scripts/summarize.py > $L/summarize_n.log 2>&1; say "summary (exit $?)"
$PY scripts/train_mlheldout.py > $L/mlheldout_n.log 2>&1; say "DFT vs predicted (exit $?)"
$PY - <<'PYEOF'
import json, os, sys
sys.path.insert(0, "scripts")
os.environ["OUT"] = "results/study_v2_top10"
import train, train_top10
d, sets, _ = train.load()
p = train.ROOT / "results/study_v2_top10/top10.json"
top = json.loads(p.read_text())
r = train_top10.ranking("refractive_index", d, sets["desc"])
K = train_top10.K
top["refractive_index"] = {"features": [n for n, _ in r[:K]], "share": [s for _, s in r[:K]],
                           "share_top": sum(s for _, s in r[:K]), "ranking": r}
p.write_text(json.dumps(top, indent=1))
print("re-ranked refractive_index:", top["refractive_index"]["features"])
PYEOF
say "top-10 ranking (exit $?)"
rm -f results/study_v2_top10/jobs/${T}__top10.json results/study_v2_top10/models/${T}__top10__s*.txt.gz
ONLY=$T OUT=results/study_v2_top10 WORKERS=1 THREADS=16 $PY scripts/train_top10.py > $L/train_top10_n.log 2>&1; say "top-10 (exit $?)"
OUT=results/study_v2_top10 $PY scripts/summarize.py > $L/summarize_top10_n.log 2>&1; say "top-10 summary (exit $?)"
rm -f redundancy/results/train/jobs/${T}__no_redundant.json redundancy/results/train/models/${T}__no_redundant__s*.txt.gz
ONLY=$T WORKERS=1 THREADS=16 $PY redundancy/scripts/train_sets.py > $L/redundancy_train_n.log 2>&1; say "redundancy models (exit $?)"
$PY redundancy/scripts/compare.py > $L/redundancy_compare_n.log 2>&1; say "redundancy compare (exit $?)"
ONLY=$T WORKERS=40 $PY scripts/random_splits.py > $L/random_splits_n.log 2>&1; say "random splits (exit $?)"
say "all finished"
