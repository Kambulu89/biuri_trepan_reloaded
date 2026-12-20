# Plano AS-TREPAN v4 — arquitetura e plano incremental (proposta para revisão)

Estado: **APROVADO pelo utilizador em 2026-12-20 (V4-a, V4-b e V4-c tal como propostos). Nada implementado.** A codificação da Fase 4.1 só começa depois de fechada a campanha `porta-d1`
(`docs/v3_nextgen/PREREGISTO_PORTA_D1.md`) e de incorporada a sua conclusão sobre M0, MV e ML (§4).
Ramo: `docs/plano-as-trepan-v4`, a partir da `main` @ f346b81.

## 0. Invariantes (valem para todas as fases)
- **Flags desligadas por omissão.** Com todas desligadas, as saídas de v1, v2, v3.4.3, Original, C4.5, MLP e FrozenOracle são
  **byte-idênticas** às da `main`. Prova-se com `validation/benchmark/equivalence_report.py` e com hashes dos baselines, em cada PR.
- **Contrato EQ e duas trilhas (CLAUDE.md §2 e §2b).** Cada mecanismo é classificado antes de ser codificado (tabela da §1):
  - **R, ontológico (Nível 1):** só pode depender da ontologia OWL. Atribui-se à ontologia apenas com ganho conjunto sobre o
    Original equivalente **e** sobre os controlos OWL permutada, grupos aleatórios e engenharia convencional.
  - **AS, não ontológico (Nível 2):** é uma melhoria do sistema, não da ontologia. Para não ser uma «melhoria só no Reloaded», fica
    disponível também na base sem ontologia (controlo `o_sel`). O ganho do AS só se atribui à ontologia pela diferença AS − `o_sel`.
  - **Produto, pós-hoc:** não muda nenhuma previsão (explicações, intervalos, GUI). Fica fora das métricas da hierarquia.
  - **Experimento separado:** muda o oráculo ou usa rótulos reais no extrator. Reporta-se à parte e **nunca** entra na hierarquia
    contra o FrozenOracle.
- **Agnosticismo.** Nada por identidade de dataset. Parâmetros globais e configuráveis. `agnosticism-guard` verde em cada PR.
- **Evidência.**
  - Cada mecanismo tem o seu pré-registo DEV antes de ser avaliado, com unidades reais e o controlo positivo estruturado da `porta-d1`.
  - Toda a seleção é interna: CV do treino e T₁/H com oráculo aninhado.
  - O teste nunca escolhe nada.
  - As unidades UCI ficam intocadas até à confirmação final de um v4 congelado.
- **GUI.** Os textos usam «Oracle» e «Fidelity».

## 1. Classificação das 7 melhorias
| # | Melhoria | Trilha | Porquê |
|---|---|---|---|
| 1a | Amostragem condicionada à variedade (cópula gaussiana / GMM local) + fronteira | **AS** (e base `O_manifold`) | Muda o amostrador do TREPAN sem usar a ontologia |
| 1b | Projeção OWL das amostras sob OWA (restrições de domínio/intervalo, disjunções) | **R** | Usa só a ontologia; sob OWA, o que não é afirmado não se nega |
| 2 | Poda pós-construção por validação + refinamento do erro residual | **AS** | Não usa a ontologia |
| 3a | Cortes oblíquos esparsos livres (2–3 variáveis) | **AS** | Não usa a ontologia |
| 3b | Cortes oblíquos restritos por conceito-pai OWL | **R** | A ontologia escolhe as variáveis combináveis |
| 4 | `SparseLeafMDL` v2 (correção de prior, guarda de BA para ≥ 3:1, `K_efetivo`) | **AS** | Não usa a ontologia |
| 5a | Descoberta de conceitos acoplados no MLP (z < 2 ou sem ontologia) | **AS** (pseudo-ontologia) | Os conceitos vêm do oráculo, não de OWL: **nunca** se atribuem à ontologia |
| 5b | Ligação opcional do `WeightedHybridOracle` (`core/hybrid_oracle.py`) | **Experimento separado** | Muda o oráculo e viola a comparação de fidelidade contra o FrozenOracle |
| 5c | `--semantic-enrichment` na GUI (já existe na CLI) | **Produto** | Só expõe uma opção já validada |
| 6 | Ancoragem híbrida em `y_real` (v3.3, β₀ = 0 por omissão) | **Experimento separado** («AS-ancorado») | Usa rótulos reais no extrator, o que é proibido no Reloaded (§2b) |
| 7a | Predição conformal nas folhas | **Produto** | Não muda a previsão pontual |
| 7b | Contrafactuais com restrições OWL (`core/plausible_counterfactuals.py`, `gui/counterfactual_panel.py`) | **Produto** | Explicação pós-hoc |
| 7c | Explicações naturais Se–Então–Exceção | **Produto** | Explicação pós-hoc |

## 2. Arquitetura
- **Módulo novo** `core/as_trepan_v4.py` com um `AS4Options` (dataclass congelada, tudo `False` ou `0` por omissão). O executor de
  avaliação e a GUI recebem esse objeto. `core/as_trepan.py` (v3.4.3) **não se altera**.
- **Um módulo por mecanismo, sem dependências cruzadas:**
  - `core/v4/manifold_sampler.py` (1a);
  - `core/v4/owl_projection.py` (1b);
  - `core/v4/validation_pruning.py` (2);
  - `core/v4/oblique_splits.py` (3a/3b);
  - `core/v4/sparse_leaf_v2.py` (4);
  - `core/v4/concept_discovery.py` (5a);
  - `core/v4/leaf_conformal.py` (7a);
  - `core/v4/natural_explanations.py` (7c).
- **Pontos de ligação ao TREPAN:** usam os ganchos que já existem (amostrador `_draw_membership_queries`/`_decision_sample`, avaliação
  de candidatos de split, pós-processamento da árvore, como o `SparseLeafMDL`). Nenhum método do Original muda de comportamento com as
  flags desligadas.
- **Avaliação:** um executor por fase em `validation/benchmark/`, ao estilo de `eval_porta_d1.py` (contagens exatas, decisões no
  relatório, brutos imutáveis com `UNIT_SHA256.json`, commit por unidade).

## 3. Fases
### Fase 4.1 — amostragem, poda, cortes oblíquos
**(1) Amostragem.**
- **1a.** O sampler `manifold` substitui o `FeatureDistributionModel` marginal por uma de duas opções:
  - uma cópula gaussiana (marginais empíricas + correlação de Spearman do nó);
  - um GMM local, com nº de componentes por BIC e teto global.

  Fica atrás da flag `sampler ∈ {marginal (omissão), copula, gmm}`. Variáveis discretas: a regra de arredondamento da ML (`porta-d1` §2).
  A amostragem de fronteira (que já existe) combina-se por fração.
- **1b.** A projeção OWL aplica às amostras só restrições **afirmadas** (OWA): intervalos de domínio, disjunções e cardinalidades.
  O que não é afirmado não se restringe. Controlos: OWL permutada e grupos aleatórios.
- **Base nova `O_manifold`** = Original + 1a, para que 1b se meça contra uma base equivalente.

**(2) Poda por validação.**
- Poda de custo-complexidade adaptada ao TREPAN: sequência de subárvores por elo mais fraco, com α escolhido em `val_fold` do treino
  pela **medida da porta escolhida na `porta-d1`**.
- Refinamento do erro residual: reexpande, com orçamento fixo, os nós de maior discordância com o oráculo. Reutiliza
  `error_focused_refinement` onde já existe.
- Critério de aceitação: menos nós sem perda (não-inferioridade) e ganho conjunto em H.

**(3) Cortes oblíquos esparsos.**
- Candidatos `w·x ≤ t` com 2 ou 3 variáveis (LDA/regressão logística L1 no nó, sobre amostras do oráculo).
- Só são aceites se o ganho de informação superar o do melhor corte axial por uma margem MDL. A interpretabilidade custa:
  1 literal oblíquo = k literais.
- **3a:** qualquer subconjunto. **3b:** só variáveis sob o mesmo conceito-pai OWL, com controlos permutado e aleatório.

### Fase 4.2 — folhas e conceitos
**(4) `SparseLeafMDL` v2.**
- Correção de prior das probabilidades do oráculo na folha.
- Para desequilíbrio ≥ 3:1, em vez de desligar (E5), aceita a folha linear só se a BA na validação interna não descer.
- `K_efetivo` = nº de classes com suporte real ≥ s_min na folha, o que reduz o limiar de suporte em multiclasse (digits).
- Critério: não-inferioridade em accuracy face a E5 (a campanha multi-seed mostrou −0,50 pp das LL no real) e ganho em r1:1.

**(5) Conceitos e oráculo.**
- **5a.** Quando z < 2 ou não há ontologia, propõe grupos de features por acoplamento no MLP (gradientes/interações), estimados só no
  treino. Entram como «pseudo-ontologia», com os mesmos controlos e reportados como **não ontológicos**.
- **5b.** `WeightedHybridOracle` só como experimento separado: a fidelidade mede-se contra o seu próprio oráculo e reporta-se à parte.
- **5c.** Opção `--semantic-enrichment` na GUI: liga a função da CLI já testada (`tests/test_cli_semantic_enrichment.py`), desligada
  por omissão.

### Fase 4.3 — ancoragem e explicações
**Contexto: exigência do orientador para a defesa (não vem do CLAUDE.md).**
- Ordem pedida em accuracy: `MLP ≥ TR > TO > C4.5`. O extrator fiel ao MLP não deve ultrapassar o próprio MLP.
- O modo padrão do AS-TREPAN v4 é destilação pura, fiel ao oráculo e sem `y_real`, o que é coerente com esta exigência e com o CLAUDE.md §2b.
- A ancoragem em `y_real` (6) fica isolada como experimento separado.
- `MLP ≥ TR` reporta-se em cada unidade como **verificação descritiva**. Não é uma restrição imposta ao algoritmo nem um critério de
  seleção.
- Um TR acima do MLP numa unidade reporta-se e investiga-se. Não se corrige.

**(6) AS-ancorado.**
- Modo separado com β₀ ∈ {0; 0,25; 0,5}, escolhido só por validação interna. β₀ = 0 ≡ desligado.
- Reportado fora da hierarquia de fidelidade. Nunca substitui o AS-TREPAN nem o Reloaded nas comparações U1–U5.

**(7) Explicações.**
- **7a.** Conformal por folha (split conformal com calibração em `val_fold` do treino; cobertura no teste só descritiva).
- **7b.** Contrafactuais com restrições OWL afirmadas (imutáveis, intervalos), reutilizando `core/plausible_counterfactuals.py` e
  `core/counterfactual_contract.py`.
- **7c.** Explicações Se–Então–Exceção derivadas dos caminhos da árvore e das exceções m-of-n.
- Tudo na GUI do AS-TREPAN, sem mudar previsões.

## 4. Pontos de decisão que dependem da `porta-d1`
| Resultado da `porta-d1` | Consequência no v4 |
|---|---|
| Regra da §5 escolhe MV ou ML | Essa é a medida de validação de **todas** as escolhas internas do v4 (poda 2, aceitação 3/4, seleção 5a) |
| ML com menor viés | Reforça 1a (amostragem na variedade) como prioridade da Fase 4.1 |
| P3 falha (o mecanismo não ganha nem no controlo positivo) | 1b e 3b descem de prioridade; primeiro um pré-registo sobre o mecanismo ontológico |
| P5 não suportada | O ganho do AS é não ontológico; o v4 reporta-o assim e os itens R têm de provar o seu contributo isolado |
| Nenhuma medida discrimina | A poda (2) usa CV de fidelidade nas linhas reais com oráculo aninhado, e a porta não se altera |

## 5. Ordem de trabalho e PRs
1. Fecho da `porta-d1`: relatório e decisão da medida.
2. **PR 4.1-a:** `AS4Options` + equivalência (flags desligadas ≡ `main`) + 1a. Pré-registo DEV 4.1-a.
3. **PR 4.1-b:** 2 (poda), avaliada sobre 4.1-a congelado.
4. **PR 4.1-c:** 3a/3b + 1b.
5. Ablação cumulativa e *leave-one-out* da Fase 4.1 em DEV. Só depois a Fase 4.2, e depois a 4.3 (que é sobretudo produto e GUI).
6. v4 congelado → pré-registo confirmatório nas unidades UCI (o único momento em que são abertas).

Cada PR leva a suíte, o verificador de agnosticismo, os testes de equivalência e o relatório A–H.

## 6. Riscos
- **Custo.** A `porta-d1` mostrou ~6× por unidade sintética. A cópula e o GMM por nó e os cortes oblíquos aumentam-no: os orçamentos
  são globais e configuráveis (`--max-wall-time-per-unit`) e nunca mudam silenciosamente a configuração científica.
- **Interpretabilidade.** Os cortes oblíquos e as folhas lineares tornam as regras mais longas. Reporta-se sempre a complexidade
  (nós, literais, literais oblíquos).
- **Atribuição.** 1a, 2, 3a, 4 e 5a são não ontológicos. Sem a base equivalente e o `o_sel`, qualquer ganho seria indevidamente
  atribuído à ontologia.

## 7. Decisões (aprovadas em 2026-12-20)
- **V4-a.** A classificação da §1, sobretudo: 5a como não ontológico; 5b e 6 como experimentos separados.
- **V4-b.** Arquitetura em módulo novo (`core/as_trepan_v4.py`), mantendo `core/as_trepan.py` intocado.
- **V4-c.** Ordem 1a → 2 → 3/1b dentro da Fase 4.1, dependente do resultado da `porta-d1`.
