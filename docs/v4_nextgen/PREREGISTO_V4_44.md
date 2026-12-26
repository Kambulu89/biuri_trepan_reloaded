# Pré-registo 4.4 — confirmação em 12 datasets da UCI

Estado: texto final. **A família P está congelada se existir `CONGELAMENTO_V4_44_P.json`**, que guarda o hash deste documento, de todo o código de `core/` e `validation/`, dos 12 dicionários e as versões das
bibliotecas; o executor recusa-se a correr com qualquer diferença. A família S congela-se à parte, em `CONGELAMENTO_V4_44_S.json`, quando houver ontologias. Este documento não volta a mudar: provas, desvios e
emendas vão para `CONGELAMENTO_V4_44.md`. À data do texto, nenhuma unidade confirmatória correu e nenhum modelo foi treinado com estes datasets.

Base: `core/reloaded_v4.py` (`BASE_OPTIONS`: GMM + cortes oblíquos livres + folhas v2), sem alterações.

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
Regra do Doc. 8: um inelegível é substituído pela primeira reserva elegível, por ordem fixa, nunca por resultados. **Saem três:** German Credit (EC1, já usado no projeto), Occupancy Detection (EC4, série
temporal) e, na inspeção de 2026-12-25, `mushroom` (EC6: 30,53 % de faltas em `stalk_root`, limite 30 %). Entram as reservas R1, R2 e R3.

Inspeção feita com os pacotes oficiais da UCI, **sem treinar nenhum modelo**. Nome, id e hash conferidos; auditorias em `docs/v4_nextgen/inspecao_v4_44/`, dicionários em `data/confirm/<id>/dictionary.json`.

| # | `<id>` | UCI | Linhas: publicadas → limpas → usadas | Atributos → colunas | Classes (menor, nas linhas usadas) |
|---|---|---|---|---|---|
| 1 | `car_evaluation` | 19 | 1728 → 1728 → 1728 | 6 → 6 | 4 (65) |
| 2 | `banknote_authentication` | 267 | 1372 → 1348 → 1348 | 4 → 4 | 2 (610) |
| 3 | `spambase` | 94 | 4601 → 4210 → 4210 | 57 → 57 | 2 (1679) |
| 4 | `statlog_vehicle_silhouettes` | 149 | 846 → 846 → 846 | 18 → 18 | 4 (199) |
| 5 | `online_shoppers_purchasing_intention` | 468 | 12 330 → 12 205 → 5000 | 17 → 76 | 2 (782) |
| 6 | `dry_bean` | 602 | 13 611 → 13 543 → 5000 | 16 → 16 | 7 (193) |
| 7 | `steel_plates_faults` | 198 | 1941 → 1941 → 1941 | 27 → 27 | 7 (55) |
| 8 | `bank_marketing` (`bank-full`, sem `duration`) | 222 | 45 211 → 45 195 → 5000 | 15 → 47 | 2 (585) |
| 9 | `rice_cammeo_osmancik` | 545 | 3810 → 3810 → 3810 | 7 → 7 | 2 (1630) |
| 10 | `phishing_websites` (R1) | 327 | 11 055 → 5849 → 5000 | 30 → 30 | 2 (2419) |
| 11 | `magic_gamma_telescope` (R2) | 159 | 19 020 → 18 905 → 5000 | 10 → 10 | 2 (1738) |
| 12 | `image_segmentation` (R3) | 50 | 2310 → 2086 → 2086 | 19 → 19 | 7 (292) |

Todos cumprem EC3, EC6 e EC7. EC9 mantém-se: 4 com categóricos ou ordinais (car, shoppers, bank, phishing), 5 multiclasse. A próxima reserva seria `contraceptive_method_choice` (30), já descarregada e inspecionada.

### 2.1 Riscos e leituras da documentação, declarados antes de qualquer resultado
1. **`bank_marketing`, "unknown".** A documentação do pacote (`bank-names.txt`) diz «Missing Attribute Values: None» e lista "unknown" como nível; a página atual da UCI marca-o como falta em `contact` e `poutcome`.
   Segue-se a do pacote: é um nível. Lido como falta, `poutcome` teria 81,8 % de faltas e o dataset falharia EC6 (`contact`, 28,8 %, passaria). **Aceite pelo utilizador (D44-f).**
2. **EC4 em `statlog_vehicle_silhouettes` e `image_segmentation`.** As linhas do primeiro são vistas sucessivas de 4 veículos em miniatura (um por classe, só os dois automóveis se confundem); as do segundo são regiões de 7
   imagens. Nem o ângulo nem a imagem vêm nos dados, por isso não se pode agrupar a partição: treino e teste têm linhas aparentadas e os valores absolutos saem otimistas. As diferenças entre braços usam as
   mesmas linhas. O Doc. 8 já aceitava R3 «com risco declarado»; aplica-se a mesma leitura aos dois. **Aceite pelo utilizador (D44-f).**
3. **`car_evaluation`:** a classe vem de um modelo de decisão publicado; uma ontologia pode espelhá-lo. Risco para S, não para P.
4. **`phishing_websites`:** 5206 duplicados exatos removidos e 64 grupos com rótulos contraditórios mantidos.
5. **`online_shoppers_purchasing_intention`:** quatro atributos são códigos sem vocabulário publicado; declaram-se os inteiros até ao maior código observado, sem olhar para o alvo.
6. **Níveis publicados que não aparecem nas linhas usadas** dão colunas constantes: 5 em `online_shoppers_purchasing_intention` e 1 (numérica) em `image_segmentation`. Mantêm-se: o dicionário é a referência.
7. **`magic_gamma_telescope`** é simulação Monte Carlo. **`steel_plates_faults`** só publica os nomes dos atributos, sem definições: EC8 fraco, relevante para a ontologia (S).

### 2.2 Ficheiros
Os pacotes ficam em `data/confirm/<id>/raw/`, fora do git; o `sha256` no dicionário garante que são os mesmos quando se voltam a descarregar.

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
base e contam como diferença zero. Só se calcula um resultado com as 120 unidades completas; se alguma falhar, as outras acabam e a falha vai ao utilizador, sem ler métricas. Uma família só corre e só se reporta com
o congelamento intacto. **O relatório de P recusa-se a abrir enquanto `CONGELAMENTO_V4_44_S.json` não existir (D44-d).** Os brutos de P ficam no ramo de resultados: até lá ninguém lê métricas
nem previsões, só tempos, RAM e falhas.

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
1. **Feito em 2026-12-25.** Descarga, `dictionary.json` e inspeção documental; substituições fixadas na §2.
2. **Ontologias, só para S** (não atrasam P): 12 ficheiros OWL em `validation/benchmark/ontologies/<id>.owl`, escritos por quem não viu resultados da 4.4, só a partir da documentação publicada (Doc. 9). O
   congelamento de S exige P intacta e que as 12 carreguem e passem o reasoner e o *quality gate*; o autor de cada uma declara-se em `CONGELAMENTO_V4_44.md`.
3. **Feito em 2026-12-25.** Executor e relatório (`validation/benchmark/{eval,report}_v4_44.py`), testados com dados fabricados. Equivalência `base_v4` ≡ `g3a_l`: previsões, oráculo, baselines e
   tamanho da árvore iguais aos brutos da 4.2 em 6 de 6 unidades de F3 (iris, wine e breast_cancer, sementes 42 e 7). Repete-se no código a congelar; o registo fica em `CONGELAMENTO_V4_44.md`.
4. **Feito em 2026-12-25.** Piloto de **custo**, família P, 4 processos em paralelo, dados sintéticos com a forma dos maiores datasets (semente 9001, só tempo e RAM; `docs/v4_nextgen/custo_v4_44/`):

   | Forma | Unidade | MLP | Árvore v4 | RAM |
   |---|---|---|---|---|
   | 5000 linhas, 110 binárias, K = 2 | 1546 s | 1116 s | 35 s | 0,55 GB |
   | 5000, 10 numéricas + 28 binárias, K = 2, 5:1 | 1245 s | 742 s | 24 s | 0,43 GB |
   | 5000, 16 numéricas, K = 7 | 1677 s | 1383 s | 42 s | 0,25 GB |
   | 4600, 57 numéricas, K = 2 | 1325 s | 723 s | 27 s | 0,42 GB |

   Estimativa para as 120 unidades de P com 4 processos: **cerca de 10 h; 14 h se todas custassem como a mais cara**. Incerteza: em dados reais as árvores podem crescer mais (na 4.2, digits demorou
   8001 s, com mais braços). S repete os baselines e junta cinco braços: custo da mesma ordem, não medido. Fica abaixo dos limites (24 h, 4 GB), por isso mantêm-se 10 sementes e 5000 linhas (D44-e).
5. Suíte completa e CI verdes; congelar P por hash. **Lançar só com a ordem do utilizador.**

## 9. Decisões (aprovadas pelo utilizador, como recomendado, em 2026-12-25 e, a D44-f, em 2026-12-26; não autorizam o lançamento)
- **D44-a.** Lista da §2, com Occupancy e German Credit substituídos por `phishing_websites` e `magic_gamma_telescope`. Depois da aprovação, a regra fixa trocou `mushroom` por `image_segmentation`.
- **D44-b.** RESPONDIDA em 2026-12-25: nunca viu resultados em *vehicle*, *mushroom* ou *heart* (§2.1).
- **D44-c.** Ordem P1 → P2. Em vez de tudo ou nada, a afirmação mais forte fica protegida se a accuracy contra o C4.5 falhar.
- **D44-d.** P1 e P2 não precisam de ontologias e podem correr primeiro, com os **resultados fechados** até as 12 ontologias estarem congeladas.
- **D44-e.** 10 sementes e teto de 5000 linhas. O piloto de custo não pediu redução.
- **D44-f.** Mantêm-se `bank_marketing`, `statlog_vehicle_silhouettes` e `image_segmentation` com os riscos declarados (§2.1, pontos 1 e 2). Depois da inspeção, nenhum dataset sai fora das regras EC.
