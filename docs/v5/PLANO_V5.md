# Plano v4.5 (Fase 5) — proposta para aprovação

Estado: **D5-a a D5-e aprovadas pelo utilizador em 2026-12-31; D5-f respondida no mesmo dia: o utilizador nunca viu resultados de modelos em nenhum dos 21 candidatos; um caso excecional substitui-se antes de qualquer treino.** **A frente 1, como aprovada, falhou o diagnóstico da §3** (`FRENTE1_DIAGNOSTICO.md`). Uma versão reduzida, GMM da v4 com blocos one-hot, passou (`FRENTE1B_GMM_BLOCOS.md`) e segue para o DEV. Nenhuma campanha se lança sem piloto de custo e ordem do utilizador (§8.1).
O pré-registo da §7 é um resumo; o definitivo congela-se por hash antes da campanha.

## 1. Ponto de partida (4.4: 12 datasets, 10 sementes, teste externo)
| Hipótese | Resultado |
|---|---|
| v4 > TREPAN Original | suportada: accuracy +1,76 pp, fidelidade +2,29 pp |
| v4 > C4.5 | **não suportada**: accuracy +0,66 pp (p = 0,088); fidelidade +2,38 pp (p = 0,0002) |
| v4 + OWL > ontologia permutada | **não suportada**: +0,03 / +0,05 pp |

A v4 perde em accuracy com o C4.5 em três datasets. Um extrator fiel tende para a accuracy do MLP, por isso o que importa é a folga entre o MLP e o C4.5:

| Dataset | MLP | C4.5 | v4 | v4 − C4.5 | MLP − C4.5 |
|---|---|---|---|---|---|
| `steel_plates_faults` | 74,51 | 72,04 | 70,10 | −1,94 | **+2,47** |
| `spambase` | 93,09 | 91,70 | 91,26 | −0,44 | **+1,39** |
| `phishing_websites` | 93,32 | 93,67 | 92,27 | −1,40 | **−0,35** |

- **Em `phishing_websites`, nem uma cópia perfeita do MLP chega ao C4.5.** Um amostrador melhor pode reduzir a perda, mas não se deve prometer que a inverta sem um MLP melhor, e o oráculo está congelado.
- Em `steel_plates_faults` e `spambase` há folga. A fidelidade da v4 é 72,41 % e 92,46 %: é aí que se perde.

Estes 12 datasets já foram vistos. Servem para motivar o plano. **Não servem para escolher parâmetros, comparar variantes nem confirmar nada.**

## 2. Regras que valem para as três frentes
- Código novo só em `core/v5/`. Os ficheiros congelados (Original, C4.5, v1, v2, v3.4.3, v4) não mudam. A v4.5 liga-se de fora, com classes derivadas, como `v4_tree_class`.
- Tudo desligado por omissão. **Prova de equivalência em cada PR:** com as opções desligadas, previsões, consultas ao oráculo, estrutura da árvore e métricas iguais bit a bit às de `aed49ca`.
- Rótulos reais e teste nunca entram no extrator. As escolhas usam só o treino e o Oracle.
- O orçamento de consultas e de nós é o da v4. O que uma frente gastar a mais também se dá ao braço de controlo.
- As frentes 1 e 2 **não são ontológicas**. O ganho delas pertence ao sistema e nunca se atribui à ontologia.
- Nada depende da identidade dos dados. As regras usam só propriedades medidas no treino, como o tipo das variáveis e o nº de linhas.

## 3. Frente 1 — amostrador para dados discretos e mistos
**Módulo:** `core/v5/discrete_manifold_sampler.py`; opção `sampler="mixed"`.

**Problema.** O GMM trata 0/1 como números reais e depois arredonda. Em dados binários isso estraga as frequências e gera combinações que não existem. Também não sabe que as colunas one-hot de uma categoria se excluem.

**Proposta: mistura de classes latentes.** Cada componente tem uma distribuição categórica por variável discreta e uma normal, só sobre as contínuas:
`p(x) = Σ_k π_k · Π_j Cat(x_j | θ_kj) · N(x_cont | μ_k, Σ_k)`

| Elemento | Escolha |
|---|---|
| Blocos one-hot | detetados pelos dados (colunas 0/1 que somam sempre 1) e tratados como uma só variável categórica |
| Nº de componentes | BIC, com o mesmo teto da v4 (5) |
| Suavização | Dirichlet simétrica; um valor nunca observado no treino não se gera |
| Caminho até ao nó | condicionamento exato nos testes de uma variável; rejeição só para m-de-n e cortes oblíquos |
| Poucas linhas no nó | modelo do treino completo, como na v4 |
| Só variáveis contínuas | usa-se o GMM da v4 sem alteração (igual bit a bit) |

**Porque não a cópula gaussiana discreta:** a cópula da v4 já trata variáveis discretas por quantis e na 4.1-a ficou atrás do GMM. Com variáveis binárias, estimar bem a correlação latente custa O(d²) ajustes. Entra como braço de comparação no DEV.

**Diagnóstico antes da árvore:** mede-se se as consultas geradas se distinguem das linhas reais reservadas (AUC de um classificador; 0,5 é o ideal) e quantas combinações impossíveis aparecem. Se isto não melhorar face ao GMM, a frente para aqui.

**Risco:** a independência dentro de cada componente pode perder pares muito ligados. O diagnóstico mostra-o.

## 4. Frente 2 — multiclasse
**Módulo:** `core/v5/multiclass_refinement.py`; opções `refinement` e `soft_leaves`.

**Aviso: uma versão desta ideia já falhou.** Na 4.1-b, poda por validação com refinamento do erro residual **perdeu** 1,24 pp de accuracy e 1,15 pp de fidelidade em dados reais. A causa mais provável, não testada: reservar 20 % do treino e podar com essa medida. O best-first do Original também já ordena os nós por `alcance × (1 − fidelidade)`. Por isso a proposta muda três coisas:

1. **Prioridade com erro fora da amostra.** `Reach(n) · E_oracle(n)`, em que `E_oracle` é o desacordo com o Oracle em consultas novas desse nó, e não nas que o construíram.
2. **Sem poda e sem retirar linhas ao treino.** A árvore da v4 fica intacta; o refinamento só acrescenta. Cada expansão só fica se reduzir o erro em consultas de validação do nó, com limite inferior a 95 % acima de zero, e se o custo MDL compensar.
3. **Orçamento fechado.** No máximo 25 % de nós a mais do que `max_nodes`. O controlo `v4+nós` recebe o mesmo orçamento sem o mecanismo novo: só conta o que o ultrapassar.

**Folhas suaves multiclasse.** Hoje uma folha linear exige `max(30, 10·K_ef)` linhas reais. Com 7 classes são 70, e a maioria das folhas fica constante. Propõe-se:
- regressão multinomial esparsa treinada nas probabilidades do Oracle, encolhida para a folha-mãe (o suporte exigido passa a depender dos parâmetros usados e não de K);
- temperatura escolhida num `val_fold` do treino, contra as probabilidades do Oracle;
- a folha só fica se, fora da dobra, a concordância **e** a balanced accuracy face ao Oracle não descerem. Caso contrário volta à folha da v4.

**Leitura:** as folhas suaves mudam a accuracy só quando mudam a classe prevista. As probabilidades reportam-se à parte.

## 5. Frente 3 — ontologia e Nível 2 (estudo separado)
### 5.1 O que ainda não foi tentado
A 3b falhou porque não acrescenta nada à 3a: ambas combinam até 3 variáveis, e a procura livre já encontra essas combinações. Um mecanismo distinto tem de usar algo que os dados não dão, nem a 3a alcança.

**Proposta: índices de conceito.** Um conceito da ontologia, com todas as suas variáveis (mais de 3), torna-se um índice único: `s_c(x) = Σ_j w_cj · x_j`.
- **Hierarquia:** o índice de um conceito-pai combina os índices dos filhos, com pesos encolhidos para os do pai. É isto que a ontologia tem e um agrupamento plano não tem.
- **Um só dicionário por árvore:** a definição paga-se uma vez no custo MDL e reutiliza-se em vários nós. A regra lê-se «índice de *desgaste* > 0,4», com a definição numa tabela.
- **Compatível com a 3a:** os índices entram como candidatos adicionais no mesmo nó, contra os mesmos cortes livres.

**Controlos, todos obrigatórios:** ontologia permutada (×3), grupos aleatórios do mesmo tamanho, agrupamento por correlação e hierarquia achatada. Só há ganho ontológico se superar todos nas duas métricas. Se vencer os outros e empatar com a achatada, o mérito é dos grupos e não da hierarquia.

**Onde pode funcionar:** domínios com hierarquia publicada e conceitos com 4 ou mais variáveis. Sem isso, o mecanismo fica inativo e a árvore é a da base.

### 5.2 Nível 2
Compara árvores v4 extraídas de dois professores:
- `T_H`: `WeightedHybridOracle` (MLP de referência + MLP com resumos por conceito);
- `T_E`: ensemble de 3 MLPs sem ontologia, com o mesmo procedimento de pesos e orçamento de treino igual ao de `T_H`.

Controlo extra: `T_H` com a ontologia permutada. A métrica principal é a **accuracy**. A fidelidade mede-se ao próprio professor e **nunca** se compara com a fidelidade ao `FrozenOracle` nem entra na hierarquia conjunta. `core/hybrid_oracle.py` não muda.

## 6. Desenvolvimento (DEV)
| Dados | Uso |
|---|---|
| Sintéticos novos: binários com dependências, one-hot, mistos, K ∈ {3, 5, 7}, classes raras, conceitos com 4 a 8 variáveis em 2 níveis | escolher e parar |
| Sintéticos **nulos**: a ontologia não tem relação com a classe | nenhum ganho deve aparecer |
| iris, wine, breast_cancer, digits (já vistos) | só regressão |
| Os 12 da 4.4 | **não se usam no DEV** |

Os sintéticos têm a forma do mecanismo, por isso um ganho neles é necessário mas não prova nada em dados reais. Foi o que aconteceu com a 3b.

**Uma frente só entra na v4.5 se:** o ganho médio nas duas métricas tiver limite inferior unilateral a 95 % acima de zero no seu cenário; não for inferior (margem 1 pp) nos outros cenários e nos 4 reais; e custar no máximo 2× o tempo da v4. Se falhar, sai e regista-se. A v4.5 é a soma das frentes que entrarem.

## 7. Confirmação (pré-registo resumido)
**As reservas R4 a R8 não chegam sozinhas.** São 5 datasets: no Wilcoxon exato o menor p possível é 1/32, por isso todos teriam de ser favoráveis. Heart (cerca de 300 linhas) e Seeds (cerca de 210) são pequenos, e Landsat tem risco de dependência espacial.

Potência para «v4.5 > C4.5» em accuracy, simulada com o desvio entre datasets da 4.4 (1,54 pp):

| Ganho médio real | 5 datasets | 12 | 16 | 20 |
|---|---|---|---|---|
| 0,66 pp (igual à v4) | 0,13 | 0,36 | 0,46 | 0,56 |
| 1,0 pp | 0,24 | 0,66 | 0,77 | 0,86 |
| 1,3 pp | 0,33 | 0,83 | 0,93 | 0,97 |

**Proposta: 16 datasets novos.** Primeiro as reservas elegíveis, por ordem; depois uma lista nova, fechada antes de qualquer treino. Candidatos **de memória, por verificar** na documentação:

| Tipo | Candidatos |
|---|---|
| Discretos ou binários | Chess (King-Rook vs King-Pawn), Tic-Tac-Toe Endgame, Splice Junction, Congressional Voting, SPECT Heart, NATICUSdroid |
| Multiclasse | Cardiotocography (3 classes), Student Dropout, Waveform, Wireless Indoor Localization, Website Phishing (3 classes), Pen-Based Digits |
| Outros | HTRU2, Mammographic Mass, Raisin, Diabetic Retinopathy Debrecen |

Aplicam-se os critérios EC1 a EC11 do Doc. 8, com substituição por ordem fixa e nunca por resultados. Já ficam de fora, pelos mesmos critérios: Nursery e Wall-Following Robot (excluídos no Doc. 8), Balance Scale (já usado em DEV) e, se a memória se confirmar, Letter (26 classes), Connect-4 (mais de 50 000 linhas), Yeast, Glass e Dermatology (classes com menos de 30 exemplos). Website Phishing e Pen-Based Digits são parecidos com datasets já usados: a inspeção decide se contam como independentes.

A lista reforça de propósito os casos fracos da v4, discretos e multiclasse. O relatório tem de o dizer.

| Ordem | Hipótese | Passa se |
|---|---|---|
| H1 | v4.5 > v4 | accuracy **e** fidelidade com p ≤ 0,05 |
| H2, só se H1 passar | v4.5 > C4.5 | idem |
| Família O, separada | índices de conceito > base e > todos os controlos | idem, e não inferior à base (margem 1 pp) |
| Família N2, separada | árvore de `T_H` > árvore de `T_E` e > `T_H` permutado | accuracy com p ≤ 0,05 |

- Unidade de inferência: o dataset. 10 sementes, partição 75/25, teto de 5000 linhas, Wilcoxon unilateral exato, tal como na 4.4.
- Braços: MLP, C4.5, Original, v4, v4.5 e `v4+nós`. O teste avalia-se uma vez. Sem análises intermédias, e nada se acrescenta depois de ver resultados.
- `MLP ≥ v4.5` e a hierarquia conjunta reportam-se em todas as unidades, sem decidir.
- A família O precisa de ontologias escritas só com a documentação, antes de abrir os resultados. Idealmente, por outra pessoa.
- Os 12 da 4.4 podem correr no fim, com a v4.5 congelada, como quadro **descritivo de dados já vistos**.

## 8. Entregas, uma por PR
| PR | Conteúdo | Para seguir |
|---|---|---|
| 5.0 | `core/v5/` vazio com opções, prova de equivalência e geradores sintéticos | CI verde |
| 5.1 | amostrador misto + diagnóstico | diagnóstico melhor do que o GMM |
| 5.2 | refinamento e folhas multiclasse | testes de sobreajuste com dados nulos |
| 5.3 | campanha DEV das frentes 1 e 2 e decisão pela §6 | relatório ao utilizador |
| 5.4 | índices de conceito e Nível 2, campanha DEV própria | relatório ao utilizador |
| 5.5 | inspeção dos datasets novos, pré-registo final, custo e congelamento | **ordem do utilizador para lançar** |

### 8.1 Tempo e CPU (revisto em 2026-12-31)
Sempre com 4 processos. Tempos reais da 4.4, pelos registos de cada unidade: família P, 120 unidades em cerca de 8 h 25; família S, 120 em cerca de 9 h 30.

| Trabalho | Estimativa | Base e incerteza |
|---|---|---|
| Confirmação principal, 160 unidades | 11 a 14 h | 4.4 real e previsão do piloto dela; até ao dobro se a v4.5 custar 2× a v4 (limite da §6) |
| Família O, índices de conceito, 160 unidades | 13 a 14 h | família S da 4.4; mais controlos fazem-na subir |
| Família N2, Nível 2, 160 unidades | **mais de 14 h, por medir** | treina vários MLPs por unidade, e o MLP foi 55 a 82 % do custo no piloto da 4.4. A estimativa anterior, 14 h, era baixa |
| Desenvolvimento, frentes 1 e 2 | **por medir; talvez dezenas de horas** | não estava estimado; a campanha DEV da 4.2 previu cerca de 40 h |
| Desenvolvimento, frente 3 e Nível 2 | **por medir** | sem base comparável |

**Regra:** antes de cada campanha, DEV ou confirmação, mede-se um piloto **só de custo** (tempo e RAM, com dados sintéticos e sem ler métricas), apresenta-se a estimativa e espera-se a ordem do utilizador.
Os testes unitários e o diagnóstico do amostrador (§3), que não treinam MLPs, não são campanhas.

## 9. Decisões (D5-a a D5-e aprovadas em 2026-12-31)
| # | Decisão | Estado |
|---|---|---|
| D5-a | Amostrador: mistura de classes latentes, com a cópula discreta só como comparação | aprovada |
| D5-b | Refinamento sem poda, com o controlo `v4+nós` | aprovada |
| D5-c | Ontologia: índices de conceito hierárquicos, em estudo separado das frentes 1 e 2 | aprovada |
| D5-d | Confirmar em 16 datasets novos em vez de só R4 a R8 | aprovada |
| D5-e | Aceitar que `phishing_websites` tem um teto dado pelo MLP e não fixar como meta batê-lo | aprovada |
| D5-f | Já viste resultados de modelos em algum dos candidatos da §7 ou em R4 a R8? | respondida em 2026-12-31: nenhum visto |

## 10. O que pode correr mal
- **A v4.5 pode não superar o C4.5 em accuracy.** O C4.5 aprende com os rótulos reais e usa em média 160 nós, contra 47 da v4. Se H2 falhar, escreve-se isso.
- A frente 2 pode voltar a falhar como na 4.1-b. Os critérios da §6 retiram-na sem afetar a frente 1.
- A ontologia pode continuar sem ganho. É o resultado mais provável à luz da 4.2 e da 4.4, e reporta-se.
