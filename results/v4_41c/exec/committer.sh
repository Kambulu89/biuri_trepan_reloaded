#!/bin/bash
# Commit + push de cada execução concluída, até a fila terminar.
cd "$(dirname "$0")/../../.." || exit 1
pass() {
  git add results/v4_41c/campaign.log results/v4_41c/exec
  for j in results/v4_41c/raw/*/*/seed*.json; do [ -e "$j" ] && git add -- "$j" "${j%.json}.sha256"; done
  git diff --cached --quiet && return
  n=$(ls results/v4_41c/raw/*/*/seed*.json 2>/dev/null | wc -l)
  git commit -q -m "4.1-c: $n/180 execuções concluídas [skip ci]

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TpZULtyr83TLmdCm5Bv7KA"
  for i in 1 2 3 4; do git push -q -u origin results/v4-41c 2>/dev/null && return; sleep $((2**i)); done; echo "push falhou"
}
while pgrep -f "start.sh --fila" >/dev/null; do pass; sleep 60; done
pass; echo "terminou: $(ls results/v4_41c/raw/*/*/seed*.json 2>/dev/null | wc -l)/180; falhas: $(grep -c FALHOU results/v4_41c/campaign.log)"
