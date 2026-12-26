#!/bin/bash
# (Re)lança a família P da 4.4 (PREREGISTO_V4_44.md). Retomável: as unidades concluídas são saltadas. Só mostra contagens, tempos, RAM e falhas (D44-d).
cd "$(dirname "$0")/../../.." || exit 1
OUT=results/v4_44; LOG=$OUT/campaign.log; TOTAL=120; PY=${V44_PYTHON:-$PWD/../venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
TRAILER='[skip ci]\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01TpZULtyr83TLmdCm5Bv7KA'
if [ "$1" = "--fila" ]; then
  "$PY" -W ignore -m validation.benchmark.eval_v4_44 run --family p --out $OUT --jobs 4 --branch results/v4-44 --trailer "$TRAILER"
  echo "$(date -u +%FT%TZ) fila terminada (código $?)"; exit
fi
n=$(ls $OUT/raw/p/*/seed*/UNIT_SHA256.json 2>/dev/null | wc -l)
pgrep -f "eval_v4_44 run" >/dev/null && { echo "já está a correr ($n/$TOTAL)"; exit 0; }
[ $n -ge $TOTAL ] && { echo "completa ($n/$TOTAL)"; exit 0; }
"$PY" -c "from validation.benchmark.eval_v4_44 import check_freeze; print('congelamento', check_freeze('p'))" || exit 1
echo "$(date -u +%FT%TZ) arranque ($n/$TOTAL feitas)" | tee -a $LOG
nohup setsid bash "$PWD/$OUT/exec/start.sh" --fila >> $LOG 2>&1 < /dev/null &
