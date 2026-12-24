#!/usr/bin/env bash
# Usage: ./run_all.sh DATASET CSV ACW      e.g. ./run_all.sh nf-unsw-v2 data.csv eq6e
set -euo pipefail
: "${3:?choose an ACW definition: eq6e, eq4_exclude or eq4_include}"
python -m unittest tests
for p in stratified disjoint; do
  if ! python splits.py --dataset "$1" --csv "$2" --protocol $p; then
    [ $p = disjoint ] || exit 1
    echo "SKIPPED disjoint protocol for $1: see the message above"; continue
  fi
  for task in binary multi; do
    for m in ajw onehop uniform noacw noisw gat egraphsage egraphsage_m eresgat elinegat mlp hgb; do
      python run.py --dataset "$1" --csv "$2" --protocol $p --model $m --task $task --acw "$3"
    done
    R=results/${1}_${p}_${task}
    for m in gat egraphsage egraphsage_m eresgat elinegat mlp hgb; do
      python bootstrap.py "${R}_ajw+$3" "${R}_$m" > /dev/null
    done
  done
done
python report.py results
