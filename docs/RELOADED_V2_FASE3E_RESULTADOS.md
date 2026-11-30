# Manifest v2 — Fase 3e: métrica de coerência `SC`, alinhamento `z`, polaridade — resultados

Âmbito exato: implementação + validação pré-registada em 30 unidades sintéticas novas (sementes 3001–3030, usadas uma única vez) + verificação empírica de `m = 3` (30 problemas × 15 sementes). Dataset-agnóstico; dados sintéticos de forma fechada; **não** é um resultado sobre datasets reais.

## Verificação empírica da meta de variância reformulada (SD dentro do problema do Δ médio de `m` sementes ≤ 1,0 pp)
Célula canónica `(marginal, beam=2)`; grupos disjuntos de `m` sementes por problema; IC90 bootstrap por problema.
| célula | m | SD dentro do problema (pp) | IC90 |
|---|---|---|---|
| canonical | 1 | 1.73 | [1.61, 1.84] |
| canonical | 3 | 1.03 | [0.90, 1.16] |
| canonical | 5 | 0.79 | [0.68, 0.89] |
| b2c_only_R | 1 | 1.50 | [1.36, 1.66] |
| b2c_only_R | 3 | 0.94 | [0.80, 1.07] |
| b2c_only_R | 5 | 0.71 | [0.60, 0.82] |

* **`m = 3` no canónico: 1,03 pp (IC90 [0,90; 1,16]) — o valor pontual fica ligeiramente acima de 1,0 pp e o IC inclui 1,0:** a estimativa analítica de 0,94 pp era otimista (o SD de uma só semente medido nesta amostra de 15 sementes foi 1,73 pp, não 1,62). **`m = 5` cumpre**: 0,79 pp, IC90 [0,68; 0,89] (superior < 1,0). Com B2-C só no Reloaded (factor exploratório): `m = 3` ⇒ 0,94 pp (IC90 [0,80; 1,07], também indeciso) e `m = 5` ⇒ 0,71 pp. Conforme a tua regra («se > 1,0, reavaliamos `m = 5` ou B2-C»): opções registadas, **decisão por tomar** (custo: `m = 5` multiplica por 5/3 os ajustes de sementes do seletor).
* A taxa de recuo do amostrador `joint` não foi capturada nas 5 sementes reais da 3d (limite documentado; no estudo sintético foi 0,0 %).

## Implementado
* `core/semantic_coherence.py` — `spearman_matrix`, `group_cohesion`, `alignment` (`A`, `z` com 200 permutações dos rótulos de grupo que preservam tamanhos; `z < 2` ⇒ `ONTOLOGY_NOT_ALIGNED`; sem pares intra-grupo ⇒ indefinido ⇒ `z = 0` e não alinhada), `split_coherence`, `tree_coherence` (`SC`), `assess`, `coherence_vector` (devolve zeros e `enabled=False` quando não alinhada). Só usa `X` de desenvolvimento (sem rótulos nem teste; testado por assinatura). **Nota:** com poucos membros agrupados o `z` não é identificável (as permutações de rótulos entre poucas features dão poucas partições distintas; `z ≥ 2` exige tipicamente ≥ 6 features agrupadas): é uma limitação do diagnóstico, não do código.
* `core/semantic_polarity.py` — `polarity_check` / `aggregate_siblings`: `≥ 80 %` do peso `Σ|e_i|` com o mesmo sinal e `min|e_i| ≥ ε`; sinal de cada `e_i` estável em `≥ 90 %` de 200 bootstraps do nó; `IG(agregado) ≥ max IG(irmão) − τ`; `e_i` = correlação com o indicador da classe-alvo `c*` (a classe com maior `Σ|corr|`; coincide com a positiva em binário); agregação = soma de features padronizadas **sem inverter sinais**. **A agregação de irmãos sob o pai ainda não existe no motor** (fase futura): o que existe é a porta de polaridade, pronta a ser chamada antes de qualquer agregação.
* Estágio Λ: opção `coherence_metric='sc'` (exige `semantic_feature_groups`; se `z < 2` o objetivo de coerência desliga-se e o estado de alinhamento fica no relato). **Omissão mantida em `'usage_rate'`** (o proxy histórico): ativar `'sc'` altera as escolhas do Pareto em produção, por isso deixei a ativação como decisão tua.

## Validação pré-registada (sementes 3001–3030; critérios commitados em `d03f00e` ANTES da execução; execução única)
* Unidade: 300 linhas, 9 features (4 escalas de uma latente «G1», 3 medidas de outra «G2», 2 sem grupo); oráculo logístico nas 210 linhas de desenvolvimento; árvores pequenas do Reloaded (λ = 1) sob a ontologia correta, a permutada (rótulos baralhados com os mesmos tamanhos) e uma partição aleatória.
* **(a) ΔSC(correta − permutada) = +0.122, IC90 [+0.096; +0.147]**, positivo em 27/30 unidades (1 empate) ⇒ **critério (a) cumprido** (limite inferior > 0).
* **(b) `z` da correta ≥ 3 em 96.7 % das unidades (≥ 90 %); |`z`| < 2 na permutada em 100 % e na aleatória em 100 % (≥ 80 % cada)** ⇒ **critério (b) cumprido**. `z` médio: correta +3.85, permutada +0.17, aleatória +0.02.
* SC médio: correta 0.315, permutada 0.193, aleatória 0.119. ΔSC(correta − aleatória) = +0.196 (IC90 [+0.158; +0.234]).
* **`VALID_FOR_PARETO = True`: a métrica discrimina a ontologia correta da permutada/aleatória neste mundo sintético.**
* **Limite que se mantém (confirmado em unidades novas):** ΔSC(R − O_T) sob a ontologia correta = +0.010, IC90 [-0.017; +0.037] (SC do Original 0.305): o intervalo inclui 0 — **não há evidência de que o Reloaded melhore a coerência**; `SC` serve para discriminar ontologias e como objetivo do Pareto, não prova ganho do Reloaded.

## Contratos executados
`tests/test_semantic_coherence.py` (7), `tests/test_semantic_polarity.py` (7: irmãos de efeitos opostos **nunca** se fundem em 60 casos aleatórios; irmãos coerentes fundem-se com sinal estável e sem perda de IG; efeito mínimo; instabilidade bootstrap; porta de IG; multiclasse; determinismo), 2 testes novos do estágio Λ (opção `sc`, `ONTOLOGY_NOT_ALIGNED`, omissão inalterada). `λ₀ = 0 ≡ Original` (testes de 1/3c/3d) e a suíte completa: ver abaixo.

## Inventário para a Fase 3f (≥ 6 datasets reais com ontologia verificada)
**Datasets reais com dados no repositório:**
| dataset | linhas × features | origem | ontologia no repo | estado da ontologia |
|---|---|---|---|---|
| iris | 150 × 4 | sklearn | `data/benchmark_ontologies_v7/iris.owl`, `validation/benchmark/ontologies/{iris,v2/iris}.owl` | `VALID_DOMAIN_ONTOLOGY` (curada pelo projeto) |
| wine | 178 × 13 | sklearn | idem `wine.owl` | idem |
| breast_cancer | 569 × 30 | sklearn | idem + `data/breast_cancer_enriched.owl`, `tests/fixtures/*`, `experiments/.../breast_cancer_v3_*` (inclui controlo permutado) | idem |
| digits | 1797 × 64 | sklearn | idem `digits.owl` | idem |
| german_credit | 1000 | `german.data` local | `validation/benchmark/ontologies/v2/german_credit.owl` + 5 propostas `proposals/german_credit/v0_draft/*` | v2 construída pelo projeto; não está no catálogo v7/v8 |
| adult | amostra estratificada de `data/dataset.arff` (48 842 linhas) | UCI | `validation/benchmark/ontologies/v2/adult.owl` (a ontologia legada `data/adult_census_full_ontology.owl` está **`CONTAMINATED_ONTOLOGY`**: contém linhas do dataset e o alvo) | v2 sem estado no catálogo; **excluir a legada** |
| diabetes_progression | sklearn (regressão) | — | `data/benchmark_ontologies_v7/diabetes_progression.owl` (`VALID_DOMAIN_ONTOLOGY`) | sem `DatasetSpec` classificatório no registo: não pronto |
Sintéticos de controlo (não contam como reais): `synthetic_binary`, `synthetic_3class`, `phys_*` (kinetic/power/bmi), os `s1/s2` e o UTI sintético.

**Leitura:** há **5 datasets reais prontos** (iris, wine, breast_cancer, digits, german_credit) + `adult` utilizável **só com a ontologia v2** — 6 candidatos com dados e ontologia no repositório, mais `diabetes_progression` se se criar o `DatasetSpec`. **Mas `data/ontology_catalog_v8.json` declara `confirmatory_ready = false`: «nenhuma ontologia com governação externa, versionada e licenciada passou o quality gate do projeto»** — todas as ontologias acima são curadas pelo próprio projeto (`independent: False`). Por isso, mesmo com 6 datasets, a leitura confirmatória deve declarar esta limitação (ou obter ontologias independentes). **Regime de potência com divisão externa 80/20:** só `breast_cancer` (dev ≈ 455), `digits`, `german_credit` e `adult` ficam em `FULL_GATE` (dev ≥ 400); `iris` (≈ 120) e `wine` (≈ 142) ficam em `LOW_POWER`. Java está disponível no ambiente (HermiT via Owlready2 em `core/ontology_reasoner.py`), mas **não executei** a verificação de consistência das ontologias nesta sessão.

## Plano do Nível 2 (`WeightedHybridOracle` + controlo `T_E`)
O que falta no `oracle_factory` aninhado (`nested_oracle_factory` só cobre o adaptador nominal sobre um estimador clonável e o `FeatureProjectedOracle`):
1. **Extrair o construtor do professor híbrido** de `TrepanSystem.train_mlp_residual_onto` (`core/trepan.py`, a partir da linha 218): hoje é código inline que treina o MLP ontológico direto (`optimize_and_calibrate_mlp`), o MLP residual (`ResidualOntologicalOracle`) e aprende os pesos na validação interna (`fit_validation_weighted_hybrid`, grelha 0,1, ganho mínimo) com gate estrito. Precisa de uma função pura `build_weighted_hybrid_teacher(X_fit_aug, y_fit, índices originais/ontológicos, preset, sementes) → (oráculo, auditoria)`, **com teste de equivalência exata** face ao comportamento atual (sem alterar o produto).
2. **Ramo `WeightedHybridOracle` no `nested_oracle_factory`:** `factory(Xf, yf)` chama esse construtor na partição de ajuste de cada dobra (mesmos hiperparâmetros e gate); o que o oráculo aninhado devolver quando o gate rejeita (`USE_ORIGINAL_TEACHER`) passa a ser o MLP Original projetado — o estágio Λ tem de registar isso (a dobra torna-se Nível 1 nessa dobra).
3. **Custo:** cada dobra reconstrói 3 MLPs + validação interna (e a CV interna dos OOF se for preciso para o residual): ≈ K× o treino híbrido do produto (não conta como linhas de oráculo, mas é tempo de CPU; a medir).
4. **`T_E` (ensemble de 3 MLPs sem ontologia):** mesma arquitetura/hiperparâmetros do componente `original`, 3 sementes, pesos pela **mesma grelha e o mesmo gate** (`fit_validation_weighted_hybrid` com componentes `{original, e2, e3}`), cada componente envolvido em `FeatureProjectedOracle` para aceitar a matriz enriquecida; mesma fábrica aninhada. Garante que o ganho do `T_H` não é um efeito de ensemble.
5. **Controlos `T_H,perm` / `T_H,rand`:** exigem construir o professor com a ontologia permutada/aleatória (o enriquecimento de features depende da ontologia): há ficheiros prontos só para `s1/s2` sintéticos e `breast_cancer` (permutado); para os outros datasets têm de ser gerados (mesmo tamanho de grupos).
6. **Protocolo:** `evaluate_unit` precisa de aceitar um `teacher_arm ∈ {T_MLP, T_H, T_E, T_H,perm, T_H,rand}` e reportar fidelidade ao MLP congelado e ao professor (já são duas colunas).
