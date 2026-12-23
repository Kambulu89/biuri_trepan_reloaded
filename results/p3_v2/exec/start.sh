#!/bin/bash
# (Re)lança a campanha P3-v2; retomável: execuções com JSON completo são saltadas.
cd "$(dirname "$0")/../../.." || exit 1
sha256sum -c --quiet docs/v4_nextgen/PREREGISTO_P3_V2.sha256 || { echo "código diferente do congelado"; exit 1; }
pgrep -f "eval_p3_v2 run" >/dev/null && { echo "já está a correr"; exit 0; }
echo "$(date -u +%FT%TZ) arranque ($(ls results/p3_v2/raw/*/seed*.json 2>/dev/null | wc -l)/80 feitas)" >> results/p3_v2/campaign.log
nohup setsid "${P3_PYTHON:-python}" -W ignore -m validation.benchmark.eval_p3_v2 run --out results/p3_v2 --jobs 4 >> results/p3_v2/campaign.log 2>&1 < /dev/null &
