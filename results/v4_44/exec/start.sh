#!/bin/bash
# (Re)lança uma família da 4.4 (PREREGISTO_V4_44.md): start.sh [s|p], por omissão s. Retomável: as unidades concluídas são saltadas.
# Só mostra contagens, tempos, RAM e falhas (D44-d).
cd "$(dirname "$0")/../../.." || exit 1
FAM=${1:-s}; case $FAM in p) LOG=campaign.log;; s) LOG=campaign_s.log;; *) echo "família desconhecida: $FAM"; exit 2;; esac
OUT=results/v4_44; LOG=$OUT/$LOG; TOTAL=120; PY=${V44_PYTHON:-$PWD/../venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
TRAILER='[skip ci]\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01TpZULtyr83TLmdCm5Bv7KA'
if [ "$2" = "--fila" ]; then
  "$PY" -W ignore -m validation.benchmark.eval_v4_44 run --family "$FAM" --out $OUT --jobs 4 --branch results/v4-44 --trailer "$TRAILER"
  echo "$(date -u +%FT%TZ) fila terminada (código $?)"; exit
fi
n=$(ls $OUT/raw/$FAM/*/seed*/UNIT_SHA256.json 2>/dev/null | wc -l)
pgrep -f "eval_v4_44 run" >/dev/null && { echo "já está a correr ($FAM $n/$TOTAL)"; exit 0; }
[ $n -ge $TOTAL ] && { echo "completa ($FAM $n/$TOTAL)"; exit 0; }
# bloqueios do git deixados por um contentor desligado a meio de um commit: só os anteriores ao arranque da máquina e sem git a correr
pgrep -x git >/dev/null || find "$(git rev-parse --git-dir)" -maxdepth 1 -name '*.lock' -not -newermt "$(uptime -s)" -delete
"$PY" -c "from validation.benchmark.eval_v4_44 import check_freeze; print('congelamento', check_freeze('$FAM'))" || exit 1
echo "$(date -u +%FT%TZ) arranque $FAM ($n/$TOTAL feitas)" | tee -a $LOG
nohup setsid bash "$PWD/$OUT/exec/start.sh" "$FAM" --fila >> $LOG 2>&1 < /dev/null &
