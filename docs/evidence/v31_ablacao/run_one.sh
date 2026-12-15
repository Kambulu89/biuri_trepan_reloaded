#!/bin/bash
ds=$1; s=$2; cd /home/user/v31_ablacao/src
t0=$(date +%s.%N)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/user/venv-biuri/bin/python -m validation.benchmark.run_v31 \
  --unit $ds $s --out /home/user/v31_ablacao/out > /home/user/v31_ablacao/logs/${ds}_${s}.txt 2>&1
rc=$?; echo "$ds $s exit=$rc wall_s=$(echo "$(date +%s.%N)-$t0"|bc) fim_em=$(date -Is)"
