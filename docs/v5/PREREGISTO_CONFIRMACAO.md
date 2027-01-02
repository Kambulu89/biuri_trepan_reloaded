# Pré-registo: confirmação da v4.5 em 16 datasets novos

Estado: **aprovado pelo utilizador em 2027-01-02, com as propostas D6-a, D6-b e D6-c da §9.** Fica congelado quando existir `CONGELAMENTO_CONFIRMACAO.json`; o lançamento exige outra ordem. À data do texto, nenhum modelo foi treinado com estes datasets.
Base: §7 de `PLANO_V5.md`, aprovada em 2026-12-31. O que difere dela está assinalado na §9.

## 1. O que se afirma e o que não se afirma
- A v4.5 (`v45`) é a v4 com blocos one-hot no amostrador, refinamento e folhas suaves. As três frentes passaram na campanha DEV, em dados sintéticos; nos 4 datasets reais do DEV não houve ganho demonstrado sobre a v4.
- **Nenhum mecanismo é ontológico e nenhum braço usa ontologia.** Um resultado favorável não confirma a hierarquia conjunta com OWL (CLAUDE.md §2).
- A métrica principal é a accuracy contra os rótulos reais. A fidelidade ao MLP reporta-se ao lado, e uma afirmação exige as duas.

## 2. Os 16 datasets
Os 21 candidatos foram fixados na §7 do plano, e o utilizador declarou nunca ter visto resultados de modelos em nenhum (D5-f). A inspeção de 2027-01-01 usou os ficheiros oficiais da UCI, sem modelos. Cinco saem pelos critérios do Doc. 8 e **ficam exatamente 16: não há reservas.**

| `<id>` | UCI | Linhas: publicadas → limpas → usadas | Atributos → colunas | Classes (menor) |
|---|---|---|---|---|
| `contraceptive_method_choice` | 30 | 1473 → 1425 → 1425 | 9 → 12 | 3 (316) |
| `heart_disease` (Cleveland) | 45 | 303 → 303 → 303 | 13 → 24 | 2 (139) |
| `wheat_seeds` | 236 | 210 → 210 → 210 | 7 → 7 | 3 (70) |
| `chess_king_rook_vs_king_pawn` | 22 | 3196 → 3196 → 3196 | 36 → 38 | 2 (1527) |
| `tic_tac_toe_endgame` | 101 | 958 → 958 → 958 | 9 → 27 | 2 (332) |
| `splice_junction_sequences` | 69 | 3190 → 3006 → 3006 | 60 → 285 | 3 (673) |
| `congressional_voting_records` | 105 | 435 → 342 → 342 | 16 → 48 | 2 (117) |
| `naticusdroid_permissions` | 722 | 29 332 → 7491 → 5000 | 86 → 86 | 2 (1751) |
| `student_dropout_and_academic_success` | 697 | 4424 → 4424 → 4424 | 36 → 247 | 3 (794) |
| `waveform_generator_v1` | 107 | 5000 → 5000 → 5000 | 21 → 21 | 3 (1647) |
| `wireless_indoor_localization` | 422 | 2000 → 2000 → 2000 | 7 → 7 | 4 (500) |
| `pen_based_handwritten_digits` | 81 | 10 992 → 10 992 → 5000 | 16 → 16 | 10 (480) |
| `htru2_pulsar_candidates` | 372 | 17 898 → 17 898 → 5000 | 8 → 8 | 2 (458) |
| `mammographic_mass` | 161 | 961 → 608 → 608 | 4 → 15 | 2 (271) |
| `raisin_varieties` | 850 | 900 → 900 → 900 | 7 → 7 | 2 (450) |
| `diabetic_retinopathy_debrecen` | 329 | 1151 → 1146 → 1146 | 19 → 19 | 2 (540) |

Dicionários em `data/confirm/<id>/dictionary.json`, auditorias em `docs/v5/inspecao_confirmacao/`. Os ficheiros originais ficam fora do git, com o sha256 no dicionário. Licença CC BY 4.0 em todos.

**Excluídos, todos por documentação ou contagem:**
| Candidato | UCI | Motivo |
|---|---|---|
| Page Blocks | 78 | EC3: a classe 3 tem 28 exemplos (mínimo 30) |
| Landsat | 146 | EC4: vizinhanças de píxeis sobrepostas; a documentação proíbe a validação cruzada |
| Cardiotocography | 193 | EC4: 2093 das 2126 linhas são segmentos de gravações repetidas (352 ficheiros, muitos sobrepostos no tempo) |
| SPECT Heart | 95 | EC8: atributos anónimos («partial diagnosis 1» a «22») |
| Website Phishing | 379 | EC1: partilha autor, domínio e atributos com `phishing_websites`, já aberto na 4.4; não se pode provar que os sites não se repetem |

### 2.1 Riscos declarados
1. **Lista enviesada de propósito** para os casos fracos da v4: 5 só com atributos discretos, 5 mistos e 7 multiclasse. As conclusões valem para esta lista.
2. **Dependência entre linhas que os dados não permitem controlar:** `pen_based_handwritten_digits` (44 pessoas, sem identificação da pessoa), `wireless_indoor_localization` (leituras do mesmo telefone) e, possivelmente, `htru2_pulsar_candidates`. Os valores absolutos podem sair otimistas; as diferenças entre braços usam as mesmas linhas. É a leitura já aceite na D44-f.
3. **`pen_based_handwritten_digits`** tem o tema de `digits` (DEV), mas outra recolha, outros atributos e outras pessoas: conta como independente.
4. **Dados gerados:** `waveform_generator_v1` é simulado; em `tic_tac_toe_endgame` a classe é uma função exata do tabuleiro.
5. **Amostras pequenas:** `wheat_seeds`, `heart_disease` e `congressional_voting_records` têm 53 a 86 linhas de teste por semente.
6. **Duplicados (EC7):** em `naticusdroid_permissions` saem 21 841 linhas e em `mammographic_mass` 353. A unidade passa a ser o perfil distinto.
7. **Leituras da documentação:** `heart_disease` fica binário (ausência contra presença). Em `mammographic_mass` sai o BI-RADS, documentado como não preditivo. Em `congressional_voting_records` o «?» é um nível e não uma falta. Em `splice_junction_sequences` os códigos ambíguos D, N, S e R contam como falta. Em `student_dropout_and_academic_success` os códigos são nominais.

## 3. Desenho
- **Unidade de inferência: o dataset (16).** Dentro de cada um, as 10 sementes do Manifest v2 e uma partição estratificada 75/25, igual para todos os braços: 160 unidades.
- Teto de 5000 linhas por subamostra estratificada determinística, como na 4.4.
- Oráculo O2 (`optimized_acc`), congelado por unidade e igual para todos. Tudo se escolhe só no treino. **O teste avalia-se uma vez.**

## 4. Braços
| Braço | Composição | Papel |
|---|---|---|
| MLP, C4.5, TREPAN Original | baselines, na versão indicada na D6-a | referências |
| `base_v4` | v4 | C3 |
| `v4_nodes` | v4 com o orçamento de nós e consultas do refinamento | descritivo |
| `v45` | v4.5 | C1, C2, C3 |

## 5. Hipóteses e decisão
Por dataset, a média das 10 sementes da diferença emparelhada. Entre datasets, Wilcoxon de sinais unilateral exato, com os zeros de Pratt. O p de uma hipótese é o maior dos p da accuracy e da fidelidade.

| Ordem | Hipótese | Passa se |
|---|---|---|
| **C1** | v4.5 > TREPAN Original | p ≤ 0,05 |
| **C2** | v4.5 > C4.5 | só se C1 passar; correção de Holm com C3 |
| **C3** | v4.5 > v4 | só se C1 passar; correção de Holm com C2 |

Holm: a menor das duas exige p ≤ 0,025 e a outra p ≤ 0,05. A probabilidade de alguma afirmação falsa fica em 5 %.

Sem decidir nada, reportam-se: IC bootstrap, datasets ganhos, v4.5 contra `v4_nodes`, v4 contra os baselines, Original contra C4.5, balanced accuracy, precision, recall, macro-F1, nós, tempos, `MLP ≥ v4.5`, cada dataset (incluindo nós, balanced accuracy, macro-F1 e a cadeia `MLP ≥ v4.5 > Original > C4.5` em accuracy) e as cinco condições da hierarquia, estas com a nota de que não há ontologia.

## 6. Potência (simulação, 1500 repetições, 16 datasets)
| Contraste | Ganho médio real em accuracy | a 5 % | a 2,5 % |
|---|---|---|---|
| Original (desvio da 4.4: 2,4 pp) | 1,76 pp, como a v4 na 4.4 | 0,75 | – |
| C4.5 (desvio 1,54 pp) | 0,66 pp, como a v4 na 4.4 | 0,46 | 0,32 |
| | 1,0 pp | 0,78 | 0,65 |
| v4 (desvio suposto 0,45 a 1,0 pp) | 0,05 pp, como nos 4 reais do DEV | 0,01 | 0,00 |
| | 0,4 pp | 0,54 | 0,38 |
| | 0,8 pp | 0,74 | 0,59 |

**Leitura honesta:** C1 é provável. C2 é incerta, e o C4.5 atual é mais forte do que o da 4.4. **C3 só passa se o ganho em dados reais for bem maior do que o observado no DEV.**

## 7. Consequências
| Resultado | O que se escreve |
|---|---|
| C1 falha | superioridade sobre o Original não demonstrada; o resto é descritivo; a v4 continua por omissão |
| C2 passa | a v4.5 supera o C4.5 nas duas métricas, nestes 16 datasets |
| C2 falha | superioridade sobre o C4.5 não demonstrada |
| C3 passa | a v4.5 pode passar a versão por omissão, por decisão do utilizador |
| C3 falha | a v4 continua por omissão; a v4.5 fica como opção |

Não se acrescentam datasets nem sementes, não há análises intermédias e nada muda depois de ver resultados. Nenhum dataset sai por desempenho.

**Falhas:** a primeira impede novos lançamentos. Um erro técnico (máquina, disco, memória) permite repetir a unidade com o mesmo código. Um erro de código pára a campanha e decide o utilizador. Um reinício da máquina não conta como falha: retomam-se as unidades em falta.

## 8. Antes de lançar
1. Decisões da §9: aprovadas.
2. Piloto de custo com dados sintéticos: feito, §10.
3. Suíte completa e CI verdes; congelamento por hash.
4. **Ordem expressa do utilizador.**

## 9. Decisões do utilizador (aprovadas em 2027-01-02)
| | Questão | Decisão |
|---|---|---|
| **D6-a** | Versão do código. Depois do congelamento do DEV, o `main` recebeu o C4.5 com as regras do J48 e correções na poda e no m-of-n do TREPAN Original, que a v4 e a v4.5 herdam | Usa-se o `main` atual: é o que o programa traz. A v4.5 confirmada não será idêntica, bit a bit, à escolhida no DEV |
| **D6-b** | Lista de 16, sem reservas, com os riscos e as leituras da §2.1 | Aceites. Se um dataset se revelar inutilizável antes do congelamento, ficam 15 e recalcula-se a potência |
| **D6-c** | Hipóteses. O plano previa v4.5 > v4 primeiro e, só se passasse, v4.5 > C4.5 | Troca-se por C1 → {C2, C3} da §5. Com a ordem do plano, a falha provável contra a v4 impediria qualquer conclusão sobre o C4.5 e o Original. A troca é anterior a qualquer resultado nestes datasets |

**Medição para a D6-a** (`docs/v5/regressao_main/`): 49 unidades do DEV repetidas com o `main` atual e comparadas com os brutos da campanha. MLP e dados iguais em todas.
| Braço | Unidades com alguma previsão diferente | Δacc média, pp (mín.; máx.) | Δfid média, pp |
|---|---|---|---|
| C4.5 | 42 | +0,11 (−5,88; +5,50) | +0,12 |
| TREPAN Original | 15 | −0,05 (−5,88; +3,57) | −0,13 |
| `base_v4` | 7 | +0,14 (−0,35; +2,94) | +0,34 |
| `v45` | 7 | +0,15 (−0,95; +2,94) | +0,35 |

Os mínimos de −5,88 vêm de `wine`, com 34 linhas de avaliação. A medição não repete a decisão do DEV: cobre 49 das 220 unidades e só estes braços.

## 10. Custo (dados sintéticos, 4 processos, semente 9001)
| Forma | Linhas × colunas, classes | Minutos por unidade | dos quais MLP | RAM, GB |
|---|---|---|---|---|
| como `student_…` | 4424 × 242, 3 | 40 | 28 | 1,12 |
| como `splice_…` | 3006 × 240, 3 | 28 | 17 | 0,81 |
| como `pen_based_…` | 5000 × 16, 10 | 25 | 19 | 0,34 |
| como `waveform_…` | 5000 × 21, 3 | 24 | 13 | 0,51 |
| como `naticusdroid_…` | 5000 × 86, 2 | 15 | 10 | 0,58 |
| pequena | 900 × 7, 2 | 2 | 1 | 0,20 |

Estimativa para as 160 unidades com 4 processos: **cerca de 8 h, com margem até 12 h** (os datasets sem forma medida foram interpolados).
