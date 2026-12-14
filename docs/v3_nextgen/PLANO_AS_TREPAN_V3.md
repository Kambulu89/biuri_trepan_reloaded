# AS-TREPAN (v3 / Next-Gen) — desenho técnico e plano de ablação

Estado: **DESENHO APROVADO com 4 decisões do responsável** (2026-12-14, ver fim do documento). Nenhum código pesado escrito; nenhuma execução. Base: `main` `a39ffd8` (inclui a aceleração exata,
PR #43). Baselines v1 e o rascunho v2 ficam intactos; tudo o que se segue entra **atrás de flags desligadas por omissão** e, com as flags desligadas,
o comportamento tem de ser **igual bit a bit** ao da `main` (prova pela comparação por unidade do A1: 5 unidades, `digits`/42 e sintético de 4 000 linhas).

## 0. Constatações que condicionam o plano

1. **Dois módulos referidos no pedido não existem na `main`.** `core/oracle_cache.py` (cache exata, com `predict` servido de `predict_proba` quando o
   contrato argmax se verifica) e `core/semantic_polarity.py` (verificação de polaridade de irmãos) estão só no ramo **`claude/reloaded-v2-fase3a`**
   (29/11–02/12, nunca integrado), juntamente com `reloaded_lambda_stage.py` (λ por cross-fit K = 3 com porta contra o Original),
   `semantic_coherence.py` (coesão de grupo por Spearman, alinhamento z), `nested_hybrid_teacher.py` (professor híbrido `T_H` e controlo de ensemble
   `T_E`) e `reloaded_v2_protocol.py`. Esse ramo também altera `core/trepan_original.py` (+126 linhas) e `core/trepan_reloaded_historical.py`
   (+128), os mesmos ficheiros congelados que o #43 acabou de mudar ⇒ **integrar o ramo inteiro não é seguro**.
2. **Já existe na `main`:** `clip(m, −λ·s, +λ·s)` (`semantic_calibration="bounded"`, `semantic_lambda_cap`; D-8); λ mestre (`semantic_lambda`) e seletor
   com porta bootstrap (`core/reloaded_selector.py`); B1 por conteúdo (`core/onto_content_weights.py`, `OntologyProcessor.source_coherence_`,
   flag `onto_weight_source`); projeção no domínio OWL (`semantic_query_projection`, B4) e medição (`validation/benchmark/b4_dominio_consultas.py`);
   consultas ativas por incerteza do oráculo (`semantic_active_query_fraction`, `_known_row_uncertainty`); destilação suave
   (`core/probabilistic_distillation.py`: `expand_soft_targets`, `expand_hybrid_targets`); `factory_balanced` (`core/mlp_balanced.py`);
   o visualizador já recebe `balanced_accuracy` e `macro_f1` (só o gráfico não os mostra).
3. **Regras do projeto que tocam diretamente as subfases (CLAUDE.md §2/§2b):**
   - no **Reloaded** só são permitidos mecanismos **ontológicos**; «uso de rótulos reais», poda/arquitetura/procura independentes da ontologia que o
     tornem diferente do Original sem ontologia são **proibidos**. Isto afeta **v3.3** (ancoragem em rótulos reais) e **v3.4-b** (folhas lineares),
     que não são mecanismos ontológicos;
   - a hierarquia conjunta (accuracy **e** fidelidade) é o critério; melhorar a accuracy à custa da fidelidade é `TRADEOFF_*`, nunca sucesso;
   - o teste externo nunca entra na seleção; dataset-agnóstico; baselines congelados.

   **Consequência de desenho:** v3.1, v3.2 e v3.4-a são extensões do Reloaded (ontológicas). **v3.3 e v3.4-b são um algoritmo distinto («AS-TREPAN
   híbrido»), avaliado como braço próprio, com protocolo separado**, e nunca contam como «ganho da ontologia» nem entram na cadeia U1–U5 do Reloaded.

## Fase 0 — reconciliação (pré-requisito, PR próprio, sem efeito científico)

Portar do ramo `claude/reloaded-v2-fase3a` **só módulos autónomos que não alteram ficheiros congelados**, um a um, com os testes desse ramo e revisão:
`core/oracle_cache.py`, `core/semantic_polarity.py`, `core/semantic_coherence.py`. As alterações do ramo a `trepan_original.py`/`trepan_reloaded_historical.py`
e o `reloaded_lambda_stage.py` ficam **fora** até se rever o que fazem face ao #43 (decisão tua). Critério: suite completa verde e A1 igual com
tolerância 0 (os módulos novos não estão em uso por omissão). Unificar a coerência: B1 usa |Pearson| (`source_coherence_`), o ramo usa Spearman —
escolher uma definição antes da v3.1.

## v3.1 — base semântica protegida + destilação suave na GUI

| Item | Mecanismo | Ficheiros | Flag (omissão) |
|---|---|---|---|
| a | B1 no fluxo da GUI: peso das `onto_*` = 1 + (W−1)·correspondência·coerência | `gui/biuri_app_complete.py` (passa a flag), `core/trepan_reloaded_extractor.py` (já tem `onto_weight_source`) | `onto_weight_source="prefix"` |
| b | λ com decaimento por profundidade: `λ(d) = λ₀·γ^d`, γ ∈ (0, 1], dentro do `clip` | `core/trepan_reloaded_historical.py` (`_calibrated_split_score`; **congelado**) | `semantic_lambda_depth_decay=1.0` (γ=1 ≡ atual) |
| c | Porta K = 3 contra λ = 0 (cross-fit, só desenvolvimento): o λ escolhido só fica se não perder para λ = 0 | `core/reloaded_selector.py` (já tem porta bootstrap) e, após a Fase 0, `oracle_cache.py` | seletor desligado por omissão |
| d | Ganho híbrido `G = (1−η(n))·IG_hard + η(n)·IG_soft`, `IG_soft` = redução de entropia das probabilidades do oráculo (média de `predict_proba` em cada lado), `η(n) = η₀·n₀/(n₀+n)` (mais peso suave onde há poucas amostras) | `core/trepan_original.py` (`_split_selection_score` é o gancho; **congelado**) + `oracle_cache.py` para não repetir consultas | `hybrid_gain_eta0=0.0` (η=0 ≡ IG atual) |
| e | Painel comparativo: barras de balanced accuracy e macro-F1 ao lado da Precision | `gui/pyqt_metrics_visualizer.py`, `gui/biuri_app_complete.py` | — (só apresentação) |

Invariantes: η₀ = 0 e γ = 1 ⇒ igual bit a bit à `main`; λ = 0 ⇒ Original (contrato EQ). **Atenção:** `IG_soft` não é um mecanismo ontológico; aplicado
só ao Reloaded viola o §2b. Proposta: aplicá-lo também ao Original como variante `O_soft` (mesma flag), e comparar Reloaded+OWL+soft contra `O_soft`.

## v3.2 — amostragem ativa na fronteira, dentro do domínio OWL

- Fração `ρ` do orçamento de consultas por nó gerada perto da fronteira do oráculo: partir de linhas reais do nó com margem baixa
  (`|p₁ − p₂| < τ` a partir de `predict_proba` em cache), perturbar com ruído gaussiano com a **covariância local** (k vizinhos reais) para preservar
  correlações, e **projetar** no domínio OWL (B4; xsd:integer, min/maxInclusive) antes de consultar. Sob *Open World Assumption*: só se recortam
  limites **declarados**; ausência de declaração não restringe.
- Ficheiros: `core/trepan_reloaded_historical.py` (`_draw_membership_queries_unfiltered`; **congelado**), `core/probabilistic_distillation.py`
  (`build_semantic_query_projector`), `validation/benchmark/b4_dominio_consultas.py` (medição).
- Flag: `boundary_query_fraction=0.0`. Consultas extra contabilizadas em `oracle_accounting_` (contrato EQ v2.0, estado S3). Orçamento total igual ao do
  Original (comparar com `O_T,tuned` de orçamento igual, como no protocolo do ramo v2).
- Nota: a geração ativa já existente (`semantic_active_query_fraction`) é guiada pela incerteza; a v3.2 só acrescenta o alvo «fronteira com covariância
  local + projeção». Medir primeiro com o B4 quantas consultas atuais saem do domínio (sonda UTI: 92 % no Original).

## v3.3 — ancoragem híbrida por incerteza + oráculo forte (algoritmo distinto)

- Alvo local de cada folha/nó: `y* = oráculo` se `margem ≥ τ` ou suporte real < `s_min`; caso contrário mistura `β·y_real + (1−β)·y_oráculo`,
  com `β = β₀·(suporte/(suporte + k))·(1 − margem)`. `β₀ = 0` recupera o modo puramente fiel ao oráculo (= AS-TREPAN sem v3.3).
- Professores admitidos (registados em `ORACLE_BUILDERS`): `factory`, `factory_balanced` (desequilíbrio ≥ 3:1), `robust` (GUI) e, após rever a Fase 0,
  `T_H` (híbrido ontológico aninhado).
- Ficheiros: módulo novo `core/hybrid_anchoring.py` + classe nova (subclasse do Reloaded **só como implementação**, identidade científica distinta).
- **Por usar rótulos reais, não é o Reloaded**: braço próprio, protocolo separado, e reporta-se sempre o compromisso fidelidade×accuracy
  (a fidelidade ao MLP deve descer por construção onde a ancoragem atua). Objetivo declarado: quebrar o teto do MLP face ao C4.5 em accuracy,
  sem reivindicar fidelidade nem atribuição à ontologia.

## v3.4 — m-of-n conceituais com polaridade + folhas lineares esparsas sob MDL

- **a (ontológico, Reloaded):** no `_best_mofn`, propor primeiro candidatos m-of-n formados por irmãos sob o mesmo conceito pai que passem a verificação de
  polaridade (`semantic_polarity.py`, após a Fase 0: ≥ 80 % do peso com o mesmo sinal, sinal estável em ≥ 90 % de 200 bootstraps, IG do agregado
  ≥ melhor IG individual − τ). Ficheiros: `core/trepan_reloaded_historical.py` (`_best_mofn`, que chama o do Original por `super()`; **congelado**).
  Flag `conceptual_mofn=False`.
- **b (não ontológico ⇒ algoritmo distinto):** folhas com regressão logística esparsa (máx. 1–2 variáveis, L1), aceites só se reduzirem o critério MDL
  (bits do modelo + bits dos erros) em validação interna K = 3. Módulo novo `core/sparse_leaf_mdl.py`. Aplicável ao Original e ao Reloaded como
  variantes `·+LL` (mesma flag), comparadas entre si; nunca como ganho da ontologia. Flag `sparse_linear_leaves=False`.

## Protocolo de ablação em DEV (antes de qualquer campanha pesada)

- **Unidades:** os 4 DEV reais com ontologia (iris, wine, breast_cancer, digits) × 5 sementes mestras × 5 réplicas do extrator (executor do A2+A5),
  mais o sintético de 4 000 linhas para custo. DEV já observado ⇒ **descritivo, nunca confirmatório**.
- **Braços por subfase**, sempre com o mesmo oráculo congelado, partição e orçamento de consultas: Original; Reloaded `main`; Reloaded + subfase;
  controlos ontologia permutada e grupos aleatórios para cada subfase ontológica (v3.1, v3.2, v3.4-a); `O_soft` para v3.1-d; braço híbrido isolado
  (v3.3, v3.4-b) com `β₀ ∈ {0; 0,25; 0,5}` decidido só por validação interna.
- **Ablação:** cumulativa (v3.1 → +v3.2 → +v3.4-a) e *leave-one-out* sobre a combinação; a v3.3/v3.4-b em braço separado.
- **Medidas:** accuracy (principal), fidelidade ao MLP, balanced accuracy, macro-F1, nós, consultas ao oráculo (lógicas e físicas), fração de consultas
  fora do domínio OWL, tempo. Estados da hierarquia conjunta por unidade (`core/hierarchy_contract.py`).
- **Aceitação de cada camada (pré-registada):** média emparelhada > 0 em accuracy **e** fidelidade contra a camada anterior, **e** acima dos controlos
  permutado/aleatório; caso contrário a camada fica desligada (sem reajustes depois de ver resultados).
- **Custo:** medir 1 unidade por dataset antes de lançar (lição da D-14: o modelo de custo não é fiável).

## Ordem proposta

Fase 0 (port + revisão) → v3.1-e (GUI, só apresentação) → v3.1-a/b/c/d → ablação DEV da v3.1 → v3.2 → v3.4-a → braço híbrido (v3.3, v3.4-b).
Cada subfase: PR próprio, flag desligada por omissão, prova de igualdade bit a bit com as flags desligadas, testes, e só depois a ablação.

## Decisões do responsável (2026-12-14)
1. **Fase 0:** portar só os módulos autónomos `core/oracle_cache.py`, `core/semantic_polarity.py`, `core/semantic_coherence.py` e os seus testes. Não integrar o
   ramo inteiro nem sobrescrever o #43. Das alterações do ramo a `trepan_original.py`/`trepan_reloaded_historical.py`: inspecionar o diff, ignorar o que a
   `main` já cobre ou conflitua com o #43, e trazer só peças pontuais úteis (p.ex. `depth_decay` `λ₀·γ^d`, correção cosmética de `export_text`) num passo
   isolado, atrás de flag, preservando a equivalência com tolerância 0.
2. **Dois trilhos:** (i) **Reloaded ontológico** = v3.1 + v3.2 + v3.4-a (só mecanismos ontológicos o distinguem do Original equivalente);
   (ii) **AS-TREPAN** = trilho (i) + v3.3 (ancoragem por incerteza) + v3.4-b (folhas lineares esparsas sob MDL), registado e avaliado como **algoritmo
   híbrido distinto**, com braço e protocolo próprios, sem atribuir esses ganhos à ontologia; mede-se se supera Original, Reloaded e C4.5.
3. **Ganho suave também no Original (`O_soft`):** λ = 0 ⇒ `R_soft ≡ O_soft`; separa o ganho da destilação suave do ganho adicional da ontologia.
   A GUI passa a mostrar balanced accuracy e macro-F1 no gráfico de comparação.
4. **Coerência por Spearman** como padrão no v3 (`SC`, `z(O, D)`, coerência de agregados); o Pearson do B1 (`source_coherence_`) fica estável por
   compatibilidade, e a unificação testa-se na ablação.
