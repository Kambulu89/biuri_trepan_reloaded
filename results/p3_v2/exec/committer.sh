#!/bin/bash
# Commit + push de cada execução concluída, até a campanha terminar.
cd "$(dirname "$0")/../../.." || exit 1
pass() {
  git add results/p3_v2/campaign.log results/p3_v2/exec
  for j in results/p3_v2/raw/*/seed*.json; do [ -e "$j" ] && git add -- "$j" "${j%.json}.sha256"; done
  git diff --cached --quiet && return
  n=$(ls results/p3_v2/raw/*/seed*.json 2>/dev/null | wc -l)
  git commit -q -m "P3-v2: $n/80 execuções concluídas

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TpZULtyr83TLmdCm5Bv7KA"
  for i in 1 2 3 4; do git push -q -u origin results/p3-v2 2>/dev/null && return; sleep $((2**i)); done; echo "push falhou"
}
while pgrep -f "eval_p3_v2 run" >/dev/null; do pass; sleep 60; done
pass; echo "terminou: $(ls results/p3_v2/raw/*/seed*.json 2>/dev/null | wc -l)/80; falhas: $(grep -c FALHOU results/p3_v2/campaign.log)"
