# Pré-registo DEV 4.1-a — amostragem na variedade (1a) — PROPOSTA para revisão

Estado: **proposta; nada executado em DEV.** Só código, testes unitários e de equivalência (PR 4.1-a). A campanha só corre depois de aprovado.
Plano: `docs/v4_nextgen/PLANO_AS_TREPAN_V4.md` (§3 Fase 4.1, §4 pontos de decisão). Entrada: relatório final da `porta-d1`
(`results/porta_d1/REPORT.md` + `COMPLEMENTO.md`, ramo `results/porta-d1`, 52e0a51).

## 0. O que a `porta-d1` fixou para este passo (§4 do plano)
- **Nenhuma medida discriminou em todos os estratos** (M0, MV e ML falham no real: Spearman < 0) ⇒ a porta D1 **não se altera**; as
  escolhas internas do v4 fazem-se em H (T₁/H, oráculo aninhado em T₁), com fidelidade e accuracy nas **linhas reais** de H.
- P3 não suportada (R(TO) não bate a OWL permutada em r1:1) ⇒ 1b/3b descem de prioridade (fora deste passo).
- ML não teve o menor viés em geral ⇒ 1a não sai reforçada, mas mantém-se como primeiro item (ordem V4-c aprovada).
- A fidelidade do Original no S_k marginal fica muito abaixo da do teste (multi-seed: bc 74 vs 94 %, wine 65 vs 92 %, digits 33 vs 84 %):
  as consultas do DrawInstance marginal saem da variedade. 1a ataca exatamente isso.

## 1. Mecanismo (implementado no PR 4.1-a, desligado por omissão)
- `AS4Options.sampler ∈ {marginal (omissão), copula, gmm}`; `manifold_min_rows = 20`; `gmm_max_components = 5` (globais).
- No gancho `_draw_membership_queries` do Original, o modelo marginal é substituído por um `ManifoldDistributionModel` ajustado às linhas
  reais do nó (≥ 20) ou ao treino completo. Tudo o resto do TREPAN (modelo local, orçamento, testes, paragem) fica igual.
- Cópula gaussiana: marginais do Original (quantil empírico + largura de banda KDE) + correlação de Spearman → Pearson, encolhida
  `λ = d/(n+d)`. GMM: componentes por BIC em 1..5 no espaço padronizado; discretas arredondadas ao valor observado mais próximo.
- Região rara para a variedade ⇒ o resto do lote vem do DrawInstance marginal (contado em `marginal_fallback_rows`); nunca se aceita
  uma consulta que viole o caminho.
- **Trilha AS (não ontológica):** não usa a ontologia ⇒ entra também do lado do Original (base `O_manifold` = Original + 1a). Nenhum
  ganho de 1a se atribui à ontologia.

## 2. Equivalência (verificada no PR, antes de qualquer campanha)
- `AS4Options()` não toca em nenhuma classe (`v4_patched_trees` é identidade; `v4_tree_class` devolve a própria classe).
- Árvore do Original com e sem o contexto v4 por omissão: `export_text`, consultas e previsões idênticas (teste).
- `core/as_trepan.py`, `core/trepan_original.py` e o Reloaded **não mudam** (o diff do PR só acrescenta ficheiros).

## 3. Braços e unidades (propostos)
- Braços: `TO` (marginal), `O_cop` (TO + cópula), `O_gmm` (TO + GMM) e `O_sel41` (escolha interna entre os três em H, Holm com m = 2
  contra TO, α = 0,05, mesmas regras e contagens exatas da `porta-d1`; recuo TO). Baselines MLP, C4.5 e FrozenOracle congelados.
- Unidades: as **mesmas 60 da `porta-d1`** (20 reais: 4 datasets DEV × 5 seeds; 40 sintéticas estruturadas). **UCI intocadas.**
- Oráculo aninhado em T₁ para as decisões em H (como no §10 da `porta-d1`); teste externo só descritivo.

## 4. Quantidades e hipóteses (fixas antes de correr)
Média por unidade sobre as seeds; IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); sinais. Accuracy e fidelidade
separadas; nós e tempo ao lado.

| Hipótese | Suportada num estrato quando |
|---|---|
| **Q1** — a variedade aproxima as consultas dos dados | fidelidade do oráculo da própria árvore nas consultas (fid_Q) mais próxima da fid em H com O_cop/O_gmm do que com TO (\|fid_Q − fid_H\| menor; LCB da redução > 0) |
| **Q2** — 1a melhora a árvore | em H: O_x − TO com LCB > 0 em fid **e** média de Δacc ≥ 0 (x = cop ou gmm, Holm m = 2) |
| **Q3** — a escolha interna não prejudica | O_sel41 − TO no teste (descritivo): médias de Δacc e Δfid ≥ 0 em todos os estratos |
| **Q4** — custo | razão de tempo O_x / TO por unidade (reporta-se; não decide) |

| Resultado | Consequência |
|---|---|
| Q2 suportada no real para algum x | `O_manifold` = TO + x passa a base de 4.1-b (poda) e do AS v4 |
| Q2 só no sintético | 1a fica disponível (flag), base de 4.1-b continua marginal |
| Q2 não suportada | 1a fica desligada; 4.1-b avança sobre o marginal |

## 5. Decisões para aprovar
- **D41-a.** Parâmetros globais: `manifold_min_rows = 20`, `gmm_max_components = 5`, encolhimento `λ = d/(n+d)`.
  Custo medido só em tempo (uma árvore do Original, um dataset real DEV, sem métricas): marginal 0,4 s, cópula 1,3 s (≈ 3×),
  GMM 12,4 s (≈ 30×, ajustes por BIC em cada nó). Com muitas variáveis o GMM pode ficar caro; o teto global de tempo
  (`--max-wall-time-per-unit`) aplica-se sem mudar a configuração científica.
- **D41-b.** Braços da §3 (sem AS v3.4.3 + 1a neste passo; entra na ablação cumulativa da Fase 4.1).
- **D41-c.** Execução como a `porta-d1`: 4 workers, ≤ 1 digits em simultâneo, `max_tasks_per_child=1`, commit por unidade.

## 6. Proibições
Mudar parâmetros depois de ver resultados; usar o teste para escolher; tocar nas unidades UCI; atribuir 1a à ontologia.
