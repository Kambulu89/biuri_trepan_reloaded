#!/bin/bash
# Commit automático por unidade concluída (só diretórios com UNIT_SHA256.json) + push para results/porta-d1.
WT=/home/user/pd1_results; OUT=results/porta_d1; LOG=/tmp/claude-0/s/567187452409/scratchpad/pd1_campaign.log
cd "$WT" || exit 1
commit_pass() {
  for idx in $(ls $OUT/raw/*/seed*/UNIT_SHA256.json 2>/dev/null); do
    d=$(dirname "$idx")
    if [ -n "$(git status --porcelain -- "$d")" ]; then
      git add -- "$d"
      u=$(echo "$d" | sed "s|$OUT/raw/||")
      git commit -q -m "porta D1 DEV: unidade $u (concluída)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014RPpYJAifyhdswzirVs2vp" && echo "$(date +%H:%M:%S) commit $u"
    fi
  done
  if [ -n "$(git log origin/results/porta-d1..HEAD --oneline 2>/dev/null)" ] || ! git rev-parse -q --verify origin/results/porta-d1 >/dev/null; then
    for i in 1 2 3 4; do git push -q -u origin results/porta-d1 2>&1 && { echo "$(date +%H:%M:%S) push ok"; break; }; sleep $((2**i)); done
  fi
}
while pgrep -f "pd1_driver.py|eval_porta_d1 run" >/dev/null; do commit_pass; sleep 120; done
commit_pass
cp "$LOG" $OUT/campaign.log 2>/dev/null && git add $OUT/campaign.log && git commit -q -m "porta D1 DEV: registo da execução

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014RPpYJAifyhdswzirVs2vp" && git push -q origin results/porta-d1 && echo "final push ok"
echo "committer terminou"
