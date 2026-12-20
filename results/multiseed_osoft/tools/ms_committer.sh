#!/bin/bash
# Commit automático por unidade concluída (só diretórios com UNIT_SHA256.json) + push para results/multiseed-osoft.
WT=/home/user/ms_results; OUT=results/multiseed_osoft; LOG=/tmp/claude-0/s/567187452409/scratchpad/ms_campaign.log
cd "$WT" || exit 1
commit_pass() {
  for idx in $(ls $OUT/raw/*/seed*/UNIT_SHA256.json 2>/dev/null); do
    d=$(dirname "$idx")
    if [ -n "$(git status --porcelain -- "$d")" ]; then
      git add -- "$d"
      u=$(echo "$d" | sed "s|$OUT/raw/||")
      git commit -q -m "multi-seed η₀×LL DEV: unidade $u (concluída)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014RPpYJAifyhdswzirVs2vp" && echo "$(date +%H:%M:%S) commit $u"
    fi
  done
  if [ -n "$(git log origin/results/multiseed-osoft..HEAD --oneline 2>/dev/null)" ] || ! git rev-parse -q --verify origin/results/multiseed-osoft >/dev/null; then
    for i in 1 2 3 4; do git push -q -u origin results/multiseed-osoft 2>&1 && { echo "$(date +%H:%M:%S) push ok"; break; }; sleep $((2**i)); done
  fi
}
while pgrep -f "ms_driver.py|eval_multiseed_osoft run" >/dev/null; do commit_pass; sleep 120; done
commit_pass
cp "$LOG" $OUT/campaign.log 2>/dev/null && git add $OUT/campaign.log && git commit -q -m "multi-seed η₀×LL DEV: registo da execução

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014RPpYJAifyhdswzirVs2vp" && git push -q origin results/multiseed-osoft && echo "final push ok"
echo "committer terminou"
