# Manifest v2 — Fase 3b: estágio Λ único (cross-fit K=3) + cache exata por fold — resultados

Âmbito exato: **execução real** do fluxo da GUI sobre as 5 sementes DEV do UTI sintético (dev=210, teste=90; ontologia correta; MLP real) com (i) o estágio semântico antigo de `tune_scientific_trepan` **substituído** pelo estágio Λ no extrator (`core/trepan_reloaded_extractor.py`) e (ii) o procedimento §9 (`evaluate_unit`, Fase 3b). Exploratório (um dataset sintético, sementes já observadas, `LOW_POWER`: dev < 400). Dados brutos: `validation/benchmark/reloaded_v2_phase3b/unit_seed*.json`; tabela: `validation/benchmark/reloaded_v2_phase3b_aggregate.py`.

## Implementado
* `core/oracle_cache.py` — cache exata por fold: chave = bytes da linha; `predict` servido da **chamada única** de `predict_proba` se `predict(X) == classes_[argmax(predict_proba(X))]` numa sonda (linhas da sonda sempre contadas), com fallback para caches separadas; contabilidade lógica/física/acertos.
* `core/reloaded_lambda_stage.py` — estágio Λ único: cross-fit K=3 estratificado, oráculo aninhado por dobra (`oracle_factory`), Original + 6 candidatos (λ∈{0,25;0,5;1} × {histórica, `bounded`}) por dobra, decisão por `select_from_predictions` sobre as previsões retidas agrupadas (porta só contra o Original; **sem C4.5** na interface; recusa de contaminação herdada), contabilidade completa, `B_max` e regra determinística de K.
* Extrator: o estágio semântico antigo só corre com `reloaded_lambda_stage=False` (reprodução histórica); por omissão corre o estágio Λ (só com ontologia efetiva) e o ajuste final usa cache apenas se λ>0.
* `fit_original_tuned_crossfit_equal_rows`: `O_T,tuned` com cross-fit nas **mesmas dobras** e orçamento igualado em **linhas físicas totais** ao Reloaded (estágio Λ + ajuste final).

## Tabela das 5 sementes (diferenças em pp no teste de 90 linhas; `*` = limite inferior bootstrap > 0)
| semente | estado | escolhido | K (motivo) | linhas físicas Λ | lógicas Λ | acertos cache | alvo 28·q_O | Λ/alvo | R total (Λ+final) | O_T,tuned total (variantes) | R≥O_T acc,fid (diff pp) | R≥O_T,tuned acc,fid (diff pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 568,039 | 1,557,434 | 64 % | 1,067,332 | 0.53 | 606,158 | 512,603 (4; excesso 0) | +0.0, +0.0 | +1.1, +3.3 |
| 7 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 53,595 | 157,231 | 66 % | 261,996 | 0.20 | 62,952 | 61,194 (5; excesso 0) | +0.0, +0.0 | +7.8*, -1.1 |
| 123 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 124,112 | 380,479 | 67 % | 246,624 | 0.50 | 132,920 | 115,280 (4; excesso 0) | +0.0, +0.0 | +0.0, -2.2 |
| 2024 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 608,569 | 1,557,308 | 61 % | 1,070,132 | 0.57 | 646,788 | 625,766 (5; excesso 0) | +0.0, +0.0 | -3.3, -1.1 |
| 11 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 285,606 | 783,548 | 64 % | 520,212 | 0.55 | 304,185 | 247,249 (4; excesso 0) | +0.0, +0.0 | +1.1, -1.1 |

acc_vs_O: média +0.00 pp; min +0.0; max +0.0; n=5
fid_vs_O: média +0.00 pp; min +0.0; max +0.0; n=5
acc_vs_T: média +1.33 pp; min -3.3; max +7.8; n=5
fid_vs_T: média -0.44 pp; min -2.2; max +3.3; n=5

## Consumo total em linhas FÍSICAS (pipeline completo; estrutural medido na execução anterior, inalterado)
| semente | estrutural (comum) | estágio Λ físico | final Original | final Reloaded (λ escolhido) | **total físico do pipeline** | Λ lógico (sem cache) | pipeline antigo (estágio semântico) |
|---|---|---|---|---|---|---|---|
| 42 | 2,248,797 | 568,039 | 38,119 | 38,119 | **2,893,074** | 1,557,434 | 3,996,103 (semântico 1,550,272) |
| 7 | 1,752,021 | 53,595 | 9,357 | 9,357 | **1,824,330** | 157,231 | 2,191,334 (semântico 387,549) |
| 123 | 1,706,574 | 124,112 | 8,808 | 8,808 | **1,848,302** | 380,479 | — |
| 2024 | 2,260,557 | 608,569 | 38,219 | 38,219 | **2,945,564** | 1,557,308 | — |
| 11 | 2,196,208 | 285,606 | 18,579 | 18,579 | **2,518,972** | 783,548 | — |

* Limite absoluto `B_max = 2,0 M` (aplicado ao estágio Λ, linhas físicas): cumprido em todas as sementes (máx. 608,569). Referência-alvo `28·q_O`: o estágio Λ ficou entre 0,20 e 0,57 da referência.
* **Taxa de acertos da cache no estágio Λ: 61–67 %** das linhas lógicas (≈ 2,7× menos consultas físicas); medido por dobra: as linhas lógicas de `predict` ≈ as de `predict_proba` ≈ 2× as físicas e `physical_predict_rows = 0`, ou seja, **todos** os `predict` foram servidos da chamada única de `predict_proba` (≈ 50 pp da taxa); os restantes ≈ 14 pp são linhas repetidas entre o Original e os candidatos da mesma dobra. A sonda de contrato custou 840 linhas por unidade (K=3), desprezável.
* Face ao estágio semântico antigo nas mesmas sementes 42 e 7 (0,39–1,55 M linhas **lógicas**): estágio Λ físico 568 mil (semente 42) e 54 mil (semente 7); o pipeline total desce de 3,996 M para ≈ 2,89 M (semente 42) e de 2,191 M para ≈ 1,82 M (semente 7). O estágio estrutural comum (1,7–2,3 M) domina agora o consumo e **não foi alterado** (fora do orçamento diferencial).

## Leitura honesta
* **Todas as 5 unidades terminaram `MIRRORED_ORIGINAL`** (nenhum candidato passou a porta com K=3 e 210 linhas de seleção agrupadas): R ≡ O_T, diferenças exatamente 0,0 por construção — **não é sucesso** nem evidência a favor/contra a ontologia. Com a partição única de 63 linhas (Fase 3a) 2 de 5 sementes eram selecionadas e uma delas degradava −8,9 pp no teste; com o cross-fit esse efeito de seleção ruidosa desapareceu neste dataset.
* R vs `O_T,tuned` (mesmas linhas físicas): acurácia +1,3 pp em média (mín. −3,3; máx. +7,8*), fidelidade −0,4 pp; como R ≡ O_T, esta é a diferença entre o Original ajustado com o mesmo orçamento e o Original base: **mede a variação do próprio ajuste do Original**, não um efeito da ontologia.
* O efeito da cache no **ajuste final do Reloaded (λ>0)** não foi medido no pipeline real (nenhuma semente selecionou λ>0); está coberto por teste exato com oráculo fechado (equivalência exata de árvore/previsões; poupança > 20 %) e, no pipeline real, pela medição do estágio Λ (candidatos Reloaded, 61–67 %).
* `B2-C` (`statistical_fallback`, amostra-base partilhada) **não** foi ativado na 3b: a partilha entre Original e candidatos faz-se pela cache exata de linhas. Fica por decidir se se acrescenta B2-C (altera o Reloaded; exige contrato próprio).
* A fábrica de oráculo aninhado cobre o adaptador nominal sobre estimador clonável e o projetor de features do oráculo híbrido; o `WeightedHybridOracle` (Nível 2) **não** é re-treinável por esta fábrica ⇒ sem oráculo aninhado o estágio recusa selecionar quando o acordo oráculo×rótulos denuncia contaminação.
* Correção feita durante a 3b: a regra de K assumia inicialmente uma razão de custo Reloaded/Original de 4,5× e forçava K=1 em 2 sementes; foi substituída pelo **custo físico medido da 1.ª dobra completa** (`K' = max k ≤ K: k·custo ≤ B_max`), porque o custo efetivo com cache ficou muito abaixo do assumido. Motivada por consumo (não por métricas de accuracy/fidelidade).
* Duas execuções falharam por erros do meu driver (captura do desenvolvimento e configuração antiga do seletor) antes de produzirem resultados; foram corrigidas e repetidas; os ficheiros em `reloaded_v2_phase3b/` são os da execução final.

## Contratos executados (testes novos)
`tests/test_oracle_cache.py` (7), `tests/test_reloaded_lambda_stage.py` (9), `tests/test_reloaded_v2_phase3a.py` (17): árvore e previsões idênticas com e sem cache (Original e Reloaded), `predict` sem 2.ª consulta, fallback exato quando o contrato argmax falha, contabilidade exata com oráculo-espião, K determinístico e fronteiras, guarda de orçamento, interface sem C4.5, recusa de contaminação, determinismo, orçamento físico do `O_T,tuned` ≤ ao do Reloaded.
