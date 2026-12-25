#!/bin/bash
# (Re)lança a campanha 4.2 (PREREGISTO_V4_42.md). Retomável: as unidades concluídas são saltadas. O teto de 48 h conta desde o primeiro arranque.
cd "$(dirname "$0")/../../.." || exit 1
OUT=results/v4_42; LOG=$OUT/campaign.log; TOTAL=460; HOURS=48
if [ "$1" = "--fila" ]; then
  first=$(cat $OUT/exec/inicio.txt); left=$(( first + HOURS*3600 - $(date +%s) ))
  [ $left -le 0 ] && { echo "$(date -u +%FT%TZ) PARAGEM: teto de $HOURS h atingido"; exit 1; }
  "${V42_PYTHON:-python}" -W ignore -m validation.benchmark.eval_v4_42 run --out $OUT --jobs 4 --heavy-first --branch results/v4-42 \
    --max-hours "$(awk "BEGIN{print $left/3600}")" --trailer "$V42_TRAILER"
  echo "$(date -u +%FT%TZ) fila terminada (código $?)"; exit
fi
sha256sum -c --quiet docs/v4_nextgen/PREREGISTO_V4_42.sha256 || { echo "código diferente do congelado"; exit 1; }
pgrep -f "eval_v4_42 run" >/dev/null && { echo "já está a correr"; exit 0; }
[ -f $OUT/exec/inicio.txt ] || date +%s > $OUT/exec/inicio.txt
echo "$(date -u +%FT%TZ) arranque ($(ls $OUT/raw/*/*/seed*/UNIT_SHA256.json 2>/dev/null | wc -l)/$TOTAL feitas)" >> $LOG
nohup setsid bash "$PWD/$OUT/exec/start.sh" --fila >> $LOG 2>&1 < /dev/null &
