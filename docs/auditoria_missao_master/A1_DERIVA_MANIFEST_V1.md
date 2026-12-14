# A1 — deriva desde o `BENCHMARK_MANIFEST_v1.json` (registo; nada foi congelado)

Estado da `main`: `bb2a3c6` (2026-12-11). O manifest v1 (`code_commit` `5788562`, 2026-10-05) não foi alterado e continua a ser o
manifest efetivo do benchmark. Este documento regista o que mudou desde o v1; **não** gera um manifest novo (ver secção 4).

## 1. Verificação do v1 contra o código e os dados atuais

`verify_manifest('validation/benchmark/BENCHMARK_MANIFEST_v1.json')` com o código de `bb2a3c6`:

- **`ok: false`**: `synthetic_binary` e `synthetic_3class` com `data_hash` diferente. O v1 fez o hash bit a bit do `X` sintético, que depende do BLAS/CPU
  (`make_classification`). O código atual arredonda a 8 casas (`SYNTHETIC_HASH_DECIMALS`) para o v2, mas a verificação do v1 compara com o hash antigo.
  Os 4 datasets reais (iris, wine, breast_cancer, digits) e as ontologias coincidem.
- **Deriva do código congelado: 5 de 11 ficheiros.**

| Ficheiro | SHA-256 no v1 | SHA-256 atual | Igual ao commit do relatório de equivalência (`1789c17`)? |
|---|---|---|---|
| `core/trepan_scientific_tuning.py` | `8bb1147a2c95…` | `1d98473c40ce…` | sim |
| `core/trepan_original.py` | `fc57a1487fd6…` | `5a4cf0d0bb75…` | não |
| `core/trepan_reloaded_historical.py` | `675dd135ddf2…` | `75a912bbea1d…` | não |
| `core/benchmark/runner.py` | `f0e54ca124ec…` | `fc9613a0f494…` | não |
| `core/benchmark/semantic.py` | `59450b35f7b3…` | `cf2a2f961fb2…` | não |

Sem deriva: `scientific_experiment_contract.py`, `c45_j48_tree.py`, `benchmark/ontology_gate.py`, `structure.py`, `metrics.py`, `analysis.py`.
O `manifest.py` atual declara mais 2 ficheiros congelados (`benchmark/preprocessing.py`, `benchmark/timing.py`) que o v1 não regista.

## 2. Commits que alteraram os ficheiros congelados desde o v1

**Até `1789c17` (2026-10-08) — cobertos pelo relatório de equivalência existente** (`docs/b1b4/manifest_v2/equivalence_v1_to_current.*`):
`2102a57` (ganho de informação por contagens, thresholds vectorizados, amostragem KDE, memo do tuning), `70a033f` (separação amostras/chamadas do oráculo,
invariantes, perfil do tuning), `631ed7c` (checkpoint/retoma do tuning). Resultado do relatório, 5 unidades DEV (iris 42/7, wine 42/7, breast_cancer 42),
ambiente numérico fixo nos dois lados: `oracle_id`, previsões dos braços A–F, fidelidade, accuracy, balanced accuracy, macro-F1, nós, folhas, profundidade,
estrutura das árvores, quality gate e contrastes **iguais (comparação exata)**; diferem só o relatório do tuning estrutural e a auditoria semântica
(metadados). Global: `FAIL` em 6 de 78 campos, todos de metadados.

**Depois de `1789c17` — sem relatório de equivalência:**

| Commit | Data | Ficheiros congelados | O que diz o commit |
|---|---|---|---|
| `e528c72` | 2026-10-13 | `trepan_reloaded_historical.py`, `benchmark/runner.py` | Etapa 2: referência pré-B1 |
| `d1043fe`, `ef8b010` | 2026-10-14 | idem | B2-C: fallback estatístico local, **experimental, desligado por omissão** |
| `91b4892` | 2026-10-14 | idem | amostragem ontologicamente coerente, **experimental, desligada por omissão** |
| `12deb9f` | 2026-10-14 | `benchmark/runner.py` | executor fatorial da análise causal D−C |
| `0c4411b` | 2026-10-15 | `benchmark/semantic.py` | controlos ontológicos M29 (+508 linhas) |
| `010619f` | 2026-11-20 | `benchmark/runner.py` | o benchmark numérico recusa atributos nominais e alvo ausente |
| `65493ca` | 2026-11-29 | `trepan_original.py`, `trepan_reloaded_historical.py` | λ mestre: «λ=1 (omissão) mantém o comportamento anterior bit a bit (testes golden EQ passam)» |

Os commits declaram que as alterações estão desligadas por omissão ou que preservam o comportamento (com testes golden), mas **não há um relatório de
equivalência exata v1 → `bb2a3c6`** com o protocolo congelado. Isso é o que a regra do projeto exige para voltar a congelar (Doc. 12, D-13; `CLAUDE.md` §3).

## 3. Outros manifests existentes

| Ficheiro | Estado | Papel |
|---|---|---|
| `validation/benchmark/BENCHMARK_MANIFEST_v1.json` | congelado | manifest efetivo do benchmark |
| `docs/b1b4/manifest_v2/BENCHMARK_MANIFEST_v2.DRAFT.json` | rascunho, `frozen=false` | desenho **confirmatório** (datasets de confirmação, sementes, margens); uma das pré-condições para congelar é «baseline hash drift resolved (D-13)», que é este A1 |
| `docs/b1b4/manifest_v3/BENCHMARK_MANIFEST_v3.DRAFT.json` | rascunho | B1+B2 e controlos M29 |
| `validation/benchmark/RELOADED_SELECTOR_MANIFEST_v1.json` | congelado | seletor do Reloaded (λ), independente do benchmark |

`tests/test_manifest_v2_draft.py` exige que **não exista** nenhum `validation/benchmark/BENCHMARK_MANIFEST_v2*`. O `latest_manifest_path()` do benchmark passaria a usar
automaticamente um v2 escrito ali.

## 4. Porque não gerei o v2 (antes da decisão)

`write_manifest()` escreveria `validation/benchmark/BENCHMARK_MANIFEST_v2.json`. Isso (a) faz falhar o teste acima na CI, (b) ocupa o número de versão reservado
ao manifest confirmatório e (c) congela código cuja equivalência ao v1 não está provada para 7 commits. Precisa de uma decisão do responsável do projeto
(ver relatório ao utilizador). Nenhum ficheiro de manifest foi criado ou alterado.

## 4b. Decisão e equivalência v1 → `bb2a3c6` (executada em 2026-12-11)

Decisão do responsável: **Opção 1, equivalência primeiro**. Os nomes ficam reservados (v2 confirmatório, v3 B1/B2), o v1 continua congelado e efetivo,
e a D-13 mantém-se. Nenhum manifest foi congelado.

Execução: as mesmas 5 unidades do relatório anterior (iris 42/7, wine 42/7, breast_cancer 42), braços A–F, ambiente numérico fixo, com o código do v1
(`5788562`) e com a `main` (`bb2a3c6`). Proveniência, ajustes de harness no lado v1 e cobertura: `docs/b1b4/manifest_v2/equivalencia_v1_bb2a3c6/proveniencia.json`.

- **Comparação por unidade** (`comparacao_por_unidade.txt`): **igual (exato, tolerância 0) nos 30 pares unidade × braço**, em 37 campos cada (split, pré-processamento,
  `oracle_id`, previsões, fidelidade, accuracy, balanced accuracy, macro-F1, nós, folhas, profundidade, estrutura das árvores, gate, auditoria semântica
  por braço), e a configuração selecionada pelo tuning é igual nas 5 unidades.
- **Relatório oficial** (`BASELINE_VS_OPTIMIZED_EQUIVALENCE.md`): `FAIL` em 6 de 78 campos, todos explicados por 2 campos que **só existem no código atual**
  (`candidate_count` no relatório do tuning; `scientific_preprocessing_id` na auditoria do split): instrumentação acrescentada depois do v1, não valores alterados.
- **Limitação encontrada na ferramenta:** `equivalence_report` agrupa os registos por dataset e braço; com duas sementes do mesmo dataset compara só uma
  (também no relatório de outubro). Por isso foi acrescentada a comparação por unidade.
- **Cobertura:** os 8 commits posteriores a `1789c17` (secção 2) estão cobertos nestas unidades. **Não coberto:** digits, outras sementes, outros
  datasets (incluindo os confirmatórios), outras máquinas, pipelines de produção e GUI.
- O rascunho `BENCHMARK_MANIFEST_v2.DRAFT.json` foi regenerado (`frozen=false`) com os hashes atuais e a referência a esta evidência
  (`code_freeze.equivalence_report_v1_to_current.a1_v1_to_bb2a3c6`). A pré-condição «baseline hash drift resolved (D-13)» fica com evidência DEV parcial;
  as restantes pré-condições do rascunho continuam por cumprir.

## 5. Plano para A2 e B1–B4 (resumo de `PLANO_CORRECCAO.md`, com o que já existe no código)

| Item | Ação planeada | Critério de conclusão | Já existe (lido no código, não validado aqui) |
|---|---|---|---|
| A2 | Braço «Original WIDE» (`max_features_per_node` = nº de atributos), sem alterar o Original canónico | Executado em todas as unidades; a ontologia compara-se com ele | não |
| B1 (P06) | Peso de divisão das colunas `onto_*` derivado do conteúdo da ontologia, não do prefixo; retirar `ONTO_FEATURE_BIAS_WEIGHT` | Ontologia permutada produz pesos diferentes da real (teste) | não: `core/feature_alignment.py:67` ainda usa o prefixo |
| B2 (P03) | Braço sem ontologia e os 3 controlos obrigatórios na produção | «Atribuível» só com ganho sobre os 3 controlos | parcial: guarda de atribuição e `--semantic-attribution` (fase 12); os controlos não são obrigatórios |
| B3 (P11) | A ontologia declara a operação da relação (razão, diferença, parte-todo) | Ontologia de outro domínio gera relações sem alterar o núcleo | parcial: anotação `derivedRelation` (`ratio\|product\|difference\|sum`) no `OntologyProcessor` (fase 3) |
| B4 (P10) | Limites físicos restringem a amostragem de consultas | Nenhuma consulta fora do domínio; efeito na fidelidade medido | parcial: `OntologySemanticGraph.domain_constraints` é usado pelo Reloaded histórico; falta medir a cobertura e o efeito |

O plano põe todos os B «sob manifest v2»: dependem da decisão da secção 4.

## 6. Alteração posterior ao A1: aceleração exata do tuning (PR #43, D-14)

Quatro otimizações exatas em `core/trepan_original.py` (ficheiro congelado no v1), a pedido da D-14, antes do congelamento do v2:

| Versão | SHA-256 de `core/trepan_original.py` |
|---|---|
| manifest v1 (`5788562`) | `fc57a1487fd6657923e76acb7d564e01c855b20ac19c045e7fd46bd78859f931` |
| `main` `bb2a3c6`/`bee2a76` (referência do A1) | `5a4cf0d0bb75be6503a434cd0337c0413ac415cf13b57fc1359660111c0a5e7b` |
| `perf/opt4-chi2` `805d2b7` (PR #43) | `a65c710680e0cc091e95fea0da0cdc2021a4278941945e4d71858a41382c0c6b` |

Equivalência contra `bee2a76`, com tolerância 0, para cada otimização isolada e para o conjunto: as 5 unidades do A1 (30 pares unidade × braço e
configuração do tuning), `digits`/42 e um sintético de 4 000 linhas (previsões e todos os campos dos 6 braços); mais as duas unidades medidas sem carga
no passo 4. Testes: `tests/test_perf_exact_*.py`. Como `bee2a76` é igual ao v1 nas unidades do A1 (secção 4b), a cadeia v1 → `bee2a76` → `805d2b7` é
exata nessas unidades. O rascunho v2 é regenerado com o hash novo (`code_freeze.files`). Ganho: `D14_PROPOSTA_ORCAMENTO.md` §4.

## 7. Alterações posteriores: camadas v3.1 atrás de flag (PR #48 e ramo `feat/v3.1-ablacao`)

O ganho híbrido (v3.1-d) e o n₀ = S_min acrescentam parâmetros a `core/trepan_original.py` com omissão que deixa o algoritmo histórico intacto
(`hybrid_gain_eta0 = 0`; com η₀ = 0 o oráculo nem é consultado com `predict_proba`). O ramo `feat/v3.1-ablacao` acrescenta ainda, no
`TrepanOriginalExtractor` da GUI, os parâmetros da opção v3.1 (vazios por omissão).

| Versão | SHA-256 de `core/trepan_original.py` |
|---|---|
| `main` `2de69e2` (PR #48, ganho híbrido) | `0257bb581c7342df4d2efee4aac355c987feff7f0179e739ff75c7e0cb65bf60` |
| `feat/v3.1-ablacao` (n₀ = S_min + opção v3.1 do extrator) | `d99a0d032372fd3fc3e1fa5b43d739d35c8606d6853b5c8479195b9b47766bf6` |

Equivalência com as flags desligadas, tolerância 0, contra as referências `bee2a76` (secção 6): PR #48 — 5 unidades do A1, `digits`/42 e o sintético
de 4 000 linhas, todos IGUAIS; `feat/v3.1-ablacao` (`bf4d285`, n₀ = S_min) — 5 unidades do A1, IGUAL em 30/30 pares unidade × braço e nas 5
configurações do tuning. Testes: `tests/test_v31_hybrid_gain.py`, `tests/test_v31_gui_options.py`.
