#!/bin/bash
# Property study on the density-model split (2026-12-08): the 605 test structures of the
# density model are the test set of every property model (train 4,908 / val 546 / test 605), and
# the refractive index is used only for a PBE gap >= 0.1 eV (build_tables.py). The Kumar-split
# results are kept in results/kumar_split/ and redundancy/results_kumar_split/ (Table 4 uses them).
#   nohup ./rerun_v3.sh > logs_v3/chain.log 2>&1 &
set -u
cd ~/pydemi/property_prediction
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$HOME/pydemi/src
PY=~/miniconda3/envs/pydemi/bin/python
L=logs_v3
mkdir -p $L
say() { echo "$(date '+%F %T') $*"; }
P17=$($PY -c 'import sys; sys.path.insert(0, "scripts"); import train; print(",".join(train.PROPS))')

say "study started"
ONLY=$P17 OUT=results/study_v2 WORKERS=17 THREADS=3 nice -n 10 $PY scripts/train.py > $L/train.log 2>&1
say "study finished (exit $?): $(grep -c '^.*done ' $L/train.log) jobs done, $(grep -c FAILED $L/train.log) failed"
$PY scripts/summarize.py > $L/summarize.log 2>&1; say "summary (exit $?)"
$PY scripts/train_mlheldout.py > $L/mlheldout.log 2>&1; say "DFT vs predicted (exit $?)"
WORKERS=17 THREADS=3 nice -n 10 $PY scripts/train_top10.py > $L/train_top10.log 2>&1; say "top-10 (exit $?)"
$PY redundancy/scripts/redundancy.py > $L/redundancy.log 2>&1; say "redundancy groups (exit $?)"
WORKERS=17 THREADS=3 nice -n 10 $PY redundancy/scripts/train_sets.py > $L/redundancy_train.log 2>&1
say "redundancy models (exit $?)"
$PY redundancy/scripts/compare.py > $L/redundancy_compare.log 2>&1; say "redundancy compare (exit $?)"
say "all finished"
