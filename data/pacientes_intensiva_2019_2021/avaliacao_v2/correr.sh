#!/bin/bash
# Uso: correr.sh TAG OWL SEED... — uma execução por semente, retomável (salta as que já têm relatório).
R=$(git rev-parse --show-toplevel); D=$R/data/pacientes_intensiva_2019_2021; OUT=${OUT:-$PWD/res}
tag=$1; owl=$2; shift 2
for s in "$@"; do
  o=$OUT/${tag}_s$s
  [ -f $o/production_report.json ] && continue
  mkdir -p $o
  ( cd $R && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/biuri_cli.py train-production \
      --data $D/pacientes_intensiva_2019_2021.arff --target Murio --owl $D/$owl --seed $s --out $o --semantic-attribution ) > $o/log.txt 2>&1
  echo "$tag s$s exit $?"
done
