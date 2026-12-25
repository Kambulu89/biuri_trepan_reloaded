# Pré-registo 4.4 — confirmação em 12 datasets da UCI (RASCUNHO)

Estado: **RASCUNHO, não congelado.** Nenhum dataset confirmatório foi aberto e nada correu. As dimensões abaixo são de memória (Doc. 8) e só se confirmam na inspeção, que não treina
modelos. As decisões D44-a a D44-e estão tomadas (§9); faltam inspeção, ontologias, executor, piloto de custo e congelamento (§8). Base: `core/reloaded_v4.py` (`BASE_OPTIONS`: GMM + cortes oblíquos livres + folhas v2), sem alterações.

## 1. O que se afirma e o que não se afirma
| Nível | Afirmação | Natureza |
|---|---|---|
| **Principal P1** | base v4 > TREPAN Original em accuracy **e** em fidelidade | do sistema v4; **não ontológica** |
| **Principal P2** (só se P1 passar) | base v4 > C4.5 em accuracy **e** em fidelidade | do sistema v4; **não ontológica** |
| **Secundária S** (família separada) | 3b (`free+owl`) contra a base v4 e contra a mesma ontologia permutada | a única ontológica |
| **Descritiva** | as cinco condições da hierarquia conjunta com v4 + OWL, `MLP ≥ v4`, complexidade | nunca é conclusão |

- «Trepan-Reloaded (v4)» é um nome visual. **Se P1 e P2 passarem, isso não confirma o requisito científico da hierarquia com OWL** (CLAUDE.md §2), porque a base não usa a ontologia.
- `Original > C4.5` não depende do nosso método. Onde falhar, a unidade é `HIERARCHY_INFEASIBLE`: reporta-se e não se exclui.
- A 3b perdeu fidelidade em F3 (não se excluiu −1 pp). O mais provável é a secundária não passar; mede-se na mesma e reporta-se.

## 2. Os 12 datasets
Regra do Doc. 8: um inelegível é substituído pela primeira reserva elegível, por ordem fixa, nunca por resultados. **Saem dois, não um:** German Credit (EC1, já usado no projeto) e Occupancy Detection
(EC4, série temporal). Entram R1 e R2.

| # | `<id>` | UCI | Dimensão esperada (n / p / classes) | A verificar na inspeção |
|---|---|---|---|---|
| 1 | `car_evaluation` | 19 | 1728 / 6 / 4 | a classe vem de um modelo de decisão conhecido: a ontologia pode espelhar o gerador (risco para S, não para P1 e P2) |
| 2 | `banknote_authentication` | 267 | 1372 / 4 / 2 | duplicados; estrutura semântica fraca |
| 3 | `spambase` | 94 | 4601 / 57 / 2 | duplicados |
| 4 | `statlog_vehicle_silhouettes` | 149 | 846 / 18 / 4 | exposição: esclarecida (§2.1) |
| 5 | `online_shoppers_purchasing_intention` | 468 | 12 330 / 17 / 2 | desequilíbrio; teto de linhas |
| 6 | `dry_bean` | 602 | 13 611 / 16 / 7 | teto de linhas |
| 7 | `steel_plates_faults` | 198 | 1941 / 27 / 7 | o alvo vem em 7 colunas 0/1; o loader precisa de uma coluna única |
| 8 | `mushroom` | 73 | 8124 / 22 / 2 | **risco EC6 (§2.1)**; exposição: esclarecida |
| 9 | `bank_marketing` | 222 | 45 211 / 16 / 2 (`bank-full`) | remover `duration` (EC5); teto de linhas |
| 10 | `rice_cammeo_osmancik` | 545 | 3810 / 7 / 2 | — |
| 11 | `phishing_websites` (R1) | 327 | 11 055 / 30 / 2 | muitos duplicados previsíveis; teto de linhas |
| 12 | `magic_gamma_telescope` (R2) | 159 | 19 020 / 10 / 2 | dados simulados; teto de linhas |

Reservas seguintes, pela ordem já fixada: `image_segmentation` (UCI 50), `page_blocks_classification` (78), `contraceptive_method_choice` (30), `heart_disease` (45), `statlog_landsat_satellite` (146), `seeds` (236).

### 2.1 Riscos encontrados ao preparar este rascunho
1. **`mushroom` pode falhar EC6.** De memória, `stalk-root` tem 2480 faltas em 8124 (30,5 %) e o limite é 30 %. Se a inspeção confirmar, sai e entra a primeira reserva elegível. O limite não se ajusta.
2. **Ficheiros de *vehicle*, *mushroom* e *heart* existiram num ambiente anterior.** `experiments/ontology_enrichment_study/RELATORIO.md` diz que se perderam e «não os usei». No repositório não há resultados deles. O Doc. 8
   não registou esta menção. **Declaração do utilizador (2026-12-25): nunca viu resultados do BIURI nesses três datasets.** Com a pesquisa no repositório, que também não encontrou nenhum, não falham EC1.
3. **`page_blocks_classification` pode falhar EC3:** de memória, a classe menor tem 28 linhas e o mínimo é 30.
4. **`image_segmentation`** tem regiões tiradas de 7 imagens (EC4, dependência de grupo). Decide-se pela documentação, antes de qualquer modelo.

Por isto convém descarregares já também as reservas 3 a 5.

### 2.2 Ficheiros
`data/confirm/<id>/raw/`, com o pacote tal como vem da UCI. O `dictionary.json` escreve-se depois, a partir da documentação publicada (`data/confirm/README.md`). A inspeção só lê dimensões, tipos, faltas, duplicados,
classes e hashes. O loader lê texto delimitado; nos pacotes com `.xlsx` usa-se o `.arff` ou o `.csv` que vier ao lado, ou uma conversão registada.

## 3. Desenho
- **Unidade de inferência = dataset** (12). Dentro de cada um, 10 sementes confirmatórias já fixadas no Manifest v2 (regra SHA-256), *holdout* estratificado 75/25, a mesma partição para todos os braços.
- **Teto de 5000 linhas** por subamostra estratificada determinística (D-14, já aprovado), aplicado depois da limpeza e antes das partições. As conclusões referem-se à subamostra.
- **Oráculo O2** (`optimized_acc`), congelado por unidade e igual para todos os braços. Seleção só no treino. **O teste externo avalia-se uma única vez.**
- Nenhuma opção da GUI entra: sem conformal, sem 5b, sem AS-ancorado, sem enriquecimento do oráculo.

## 4. Braços
| Braço | Composição | Para |
|---|---|---|
| MLP, C4.5, TREPAN Original | baselines congelados | todos |
| **`base_v4`** | GMM + 3a (`free`) + folhas v2 | P1, P2 |
| **`v4_owl`** | `base_v4` com `free+owl` | S |
| `v4_perm` ×3 | `v4_owl` com a ontologia permutada | S |
| `v4_mlp` | `free+mlp` (5a), controlo sem ontologia | S, descritivo |

## 5. Hipóteses e decisão
Por dataset, a média das 10 sementes da diferença emparelhada. Entre datasets, **Wilcoxon de sinais unilateral exato, α = 5 %**. Cada afirmação exige as duas métricas (interseção-união, sem correção adicional).

| Ordem | Hipótese | Passa se |
|---|---|---|
| **P1** | `base_v4` − Original | accuracy e fidelidade com p ≤ 0,05 |
| **P2** | `base_v4` − C4.5, testada só se P1 passar | idem |
| **S1** | `v4_owl` não inferior a `base_v4` (margem 1 pp) | limite inferior unilateral a 95 % > −1 pp nas duas métricas |
| **S2** | `v4_owl` − média de `v4_perm`, só se S1 passar | accuracy e fidelidade com p ≤ 0,05 |
| **S3** | `v4_owl` − `base_v4`, só se S2 passar | idem |

Só S1, S2 e S3 juntas permitem falar em ganho da ontologia em dados reais. A família S tem o seu próprio 5 % e o relatório di-lo. Empates por dataset ficam na análise como diferença zero.

**Precisões fixadas ao escrever o executor, antes de abrir qualquer dado:** os zeros entram na ordenação e não somam (Pratt), com postos médios nos empates e enumeração completa; o limite
inferior de S1 é o da t unilateral sobre os 12 datasets; a subamostra usa o índice da linha na tabela já limpa. Se a ontologia não agrupar atributos, `v4_owl` e as permutadas são a própria
base e contam como diferença zero. Só se calcula um resultado com as 120 unidades completas; se alguma falhar, paro e trago-te a falha sem ler métricas. Uma família só corre e só se reporta com
o congelamento intacto, o que mantém P fechada até o decidires (D44-d).

Também se reporta, sem decidir: IC bootstrap sobre datasets, nº de datasets ganhos, balanced accuracy, precision, macro-F1, recall, nós e literais, cada dataset em separado.

## 6. Potência
Simulação com 12 datasets (4000 repetições) e efeitos `N(m, s)` tirados da tabela F3 da 4.2 (`results/v4_42/LEITURA.md`):

| Contraste | m (pp) | s |
|---|---|---|
| accuracy / fidelidade contra o Original | 3,10 / 2,91 | 1,63 / 1,92 |
| accuracy / fidelidade contra o C4.5 | 3,07 / 4,24 | 3,60 / 2,43 |

| Efeito real face a F3 | P1 | P1 e P2 |
|---|---|---|
| igual | > 0,99 | 0,85 |
| 75 % | 0,97 | 0,61 |
| 50 % | 0,70 | 0,22 |
| 25 % | 0,14 | 0,01 |

**Base fraca:** são só 4 datasets, já vistos e usados para escolher esta configuração, por isso o efeito real tende a ser menor. Supõe contrastes independentes. O elo mais fraco é a accuracy contra o C4.5. Para S não há
estimativa que sustente boa potência.

## 7. Consequências
| Resultado | O que se escreve |
|---|---|
| P1 e P2 | a base v4 supera os dois baselines nestes 12 datasets; o ganho não é ontológico |
| só P1 | supera o Original; a superioridade sobre o C4.5 não ficou demonstrada |
| P1 falha | não sustentada; P2 passa a descritiva |
| S1 a S3 passam | há ganho da ontologia em dados reais, além de melhorar a base v4 |
| S falha em qualquer passo | não demonstrado; a 3b continua opção desligada |

Não se acrescentam datasets nem sementes, não há análises intermédias e nada muda depois de ver resultados. Falhas e tempos esgotados contam-se e reportam-se.

## 8. Antes de lançar (por esta ordem)
1. Tu descarregas os ficheiros; eu escrevo os `dictionary.json` e corro a inspeção documental. As substituições fixam-se aqui.
2. **Ontologias, só para S:** 12 ficheiros OWL, escritos sem ver resultados e congelados por hash (Doc. 9).
3. **Feito em 2026-12-25.** Executor e relatório (`validation/benchmark/{eval,report}_v4_44.py`), testados com dados fabricados. Equivalência `base_v4` ≡ `g3a_l`: previsões, oráculo, baselines e
   tamanho da árvore iguais aos brutos da 4.2 em 6 de 6 unidades de F3 (iris, wine e breast_cancer, sementes 42 e 7). A repetir no código congelado.
4. Piloto de **custo** em dados sintéticos com a forma dos maiores datasets (semente 9001, só tempo e RAM). Ainda não há estimativa de horas para a v4 com 3750 linhas de treino.
5. Congelar por hash código, datasets, ontologias e este documento. **Lançar só com a tua ordem.**

## 9. Decisões (D44-a, c, d, e aprovadas pelo utilizador em 2026-12-25, como recomendado; não autorizam o lançamento)
- **D44-a.** Lista da §2, com Occupancy e German Credit substituídos por `phishing_websites` e `magic_gamma_telescope`.
- **D44-b.** RESPONDIDA em 2026-12-25: nunca viu resultados em *vehicle*, *mushroom* ou *heart* (§2.1).
- **D44-c.** Ordem P1 → P2. Recomendo-a: em vez de tudo ou nada, a afirmação mais forte fica protegida se a accuracy contra o C4.5 falhar.
- **D44-d.** Quem escreve as ontologias. P1 e P2 não precisam delas. Se demorarem, recomendo correr P1 e P2 primeiro e **manter os resultados fechados** até as ontologias estarem congeladas.
- **D44-e.** 10 sementes e teto de 5000 linhas. O piloto pode mostrar que é caro demais; a redução decide-se antes de congelar.
