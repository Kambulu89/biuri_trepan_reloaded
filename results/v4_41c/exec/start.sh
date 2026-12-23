#!/bin/bash
# (Re)lança a campanha 4.1-c pela ordem pré-registada (E1, E3, E2); retomável: execuções com JSON completo são saltadas.
cd "$(dirname "$0")/../../.." || exit 1
if [ "$1" = "--fila" ]; then
  # um estudo incompleto não bloqueia o seguinte: o relatório recusa calcular estudos incompletos
  for s in e1 e3 e2; do "${V41C_PYTHON:-python}" -W ignore -m validation.benchmark.eval_v4_41c run --study $s --out results/v4_41c --jobs 4; done
  echo "$(date -u +%FT%TZ) fila terminada"; exit
fi
sha256sum -c --quiet docs/v4_nextgen/PREREGISTO_V4_41C.sha256 || { echo "código diferente do congelado"; exit 1; }
pgrep -f "start.sh --fila" >/dev/null && { echo "já está a correr"; exit 0; }
echo "$(date -u +%FT%TZ) arranque ($(ls results/v4_41c/raw/*/*/seed*.json 2>/dev/null | wc -l)/180 feitas)" >> results/v4_41c/campaign.log
nohup setsid bash "$PWD/results/v4_41c/exec/start.sh" --fila >> results/v4_41c/campaign.log 2>&1 < /dev/null &
