# Pré-registo DEV 4.1-b — poda por validação + refinamento do erro residual sobre O_gmm

Estado: **APROVADO pelo utilizador em 2026-12-21 (D41b-a a D41b-c).** Antes da aprovação só correram código, testes e uma unidade de medição de custo (fora da contagem).
Plano: `docs/v4_nextgen/PLANO_AS_TREPAN_V4.md` §3 (2). Entrada: 4.1-a (`results/v4_41a/REPORT.md`, `DECISAO.md`): base
`O_manifold` = **TO + GMM**; `O_sel41` não adotado.

## 1. Mecanismo (PR 4.1-b, desligado por omissão)
- `AS4Options.validation_pruning` (omissão `False`), `prune_val_fraction = 0,2`, `refine_extra_nodes` (omissão 0; exige a poda).
- **Poda de custo-complexidade (elo mais fraco):** custo de um nó como folha `R(t) = reach(t)·(1 − fid(t))` — as mesmas quantidades da
  prioridade best-first do Original (`Reach·E`), no conjunto de decisão do nó (linhas reais + consultas ao oráculo).
- **Escolha de α (validação interna):** 20 % das linhas de treino (estratificadas pelo rótulo do **oráculo**) ficam de fora; a árvore
  cresce nos 80 %; entre os α da sequência fica o **maior** cuja fidelidade ao oráculo na validação é ≥ à da árvore sem poda.
  Rótulos reais nunca entram. Depois a árvore cresce no treino completo e é podada com esse α.
- **Refinamento do erro residual:** orçamento extra de `refine_extra_nodes` nós (consultas na mesma proporção), gasto pelo best-first do
  Original nos nós de maior `Reach·E`; a poda por validação remove depois o que não melhora a fidelidade em validação. Não há critério
  de expansão novo: é o do Original com mais orçamento, filtrado pela validação.
- Custo: cada árvore cresce duas vezes (calibração + final); as consultas da calibração contam-se na auditoria.
- **Trilha AS (não ontológica).** Equivalência: com as omissões nenhuma classe muda (testes; `core/trepan_original.py` intocado).

## 2. Braços e unidades
- `TO`, `O_gmm` (base), `O_gmm+P` (poda), `O_gmm+P+R` (poda + refinamento, `refine_extra_nodes = 16`). MLP, C4.5, FrozenOracle congelados.
- As **mesmas 60 unidades** da `porta-d1`/4.1-a, mesmo T₁/H e oráculo aninhado em T₁. **UCI intocadas.** Teste só descritivo.

## 3. Hipóteses (fixas antes de correr; em H, contra O_gmm; média por unidade, IC 95 % bootstrap sobre unidades)
| Hipótese | Suportada num estrato quando |
|---|---|
| **B1** — a poda reduz a árvore | razão de nós O_gmm+P / O_gmm com limite superior do IC < 1 |
| **B2** — sem perda | O_gmm+P − O_gmm: limite inferior do IC > −1 pp em Δacc **e** em Δfid |
| **B3** — o refinamento ganha | O_gmm+P+R − O_gmm: limite inferior do IC > 0 em Δfid **e** média de Δacc ≥ 0 |

| Resultado (estrato real) | Consequência |
|---|---|
| B1 e B2 | a poda entra na base para a 4.1-c |
| B3 (com B2 do braço P+R) | o refinamento também entra |
| B1 sem B2 | a poda fica disponível mas desligada (perde desempenho) |
| nada | 4.1-c avança sobre O_gmm |

## 4. Decisões para aprovar
- **D41b-a.** `prune_val_fraction = 0,2`; `refine_extra_nodes = 16` (global); regra «maior α sem perda de fidelidade em validação».
- **D41b-b.** Margem de não-inferioridade δ = 1 pp (B2).
- **D41b-c.** Execução como a 4.1-a (4 workers, ≤ 1 digits, processo novo por unidade, commit por unidade).

## 5. Custo medido (uma unidade digits, fora da contagem)
Unidade digits s42 completa (executor desta campanha, `--jobs 1`, fora da contagem): **5070 s (≈ 85 min)**, RAM máxima do worker
**1,1 GB**. Ajustes em T₁ dessa unidade (só tempo e nós, sem métricas): TO 10 s / 227 nós; O_gmm 269 s / 239; O_gmm+P 623 s
(239 → 205 nós); O_gmm+P+R 699 s (253 → 219 nós). A 4.1-a levou ≈ 41 min na mesma unidade: a poda custa ≈ 2× (duas árvores por braço).
**Estimativa da campanha:** 5 unidades digits em série ≈ 7 h; as restantes 55 correm em paralelo nos outros 3 workers ⇒ **≈ 7–9 h**
(vs. ≈ 3 h da 4.1-a). Regra de paragem: > 2× a estimativa (> 18 h) ou RAM de um worker > 4 GB ⇒ parar e reportar sem mudar parâmetros.

## 6. Proibições
Mudar parâmetros depois de ver resultados; usar o teste para escolher; usar rótulos reais na poda; tocar nas unidades UCI; atribuir 2
à ontologia.
