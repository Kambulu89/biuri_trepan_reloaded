# Pré-registo DEV 4.1-c — cortes oblíquos (3a, 3b) e projeção OWL (1b) sobre O_gmm

Estado: **APROVADO pelo utilizador em 2026-12-23 (D41c-a a D41c-g; em D41c-d mantém-se a campanha E2).** Na aprovação nenhum mecanismo estava
codificado e nenhuma campanha tinha corrido. Só se calibrou o gerador dos cenários (§3), com sementes fora da contagem. As campanhas só se lançam com
ordem explícita (§8.6).
Plano: `PLANO_AS_TREPAN_V4.md` §3 (1) e (3). Entradas: 4.1-a (base `O_gmm`), 4.1-b (poda e refinamento desligados), P3-v2 (suportada:
1b e 3b avançam, com a permutação acoplada como controlo obrigatório).

## 1. Perguntas
O P3-v2 mostrou que o mecanismo distingue a ontologia certa. A engenharia convencional igualou-a, porque os grupos se liam na
correlação. A 4.1-c pergunta, quando **não** se leem na correlação:
1. **3b (R):** restringir os cortes oblíquos aos conceitos-pai da OWL acrescenta algo à base, à engenharia convencional e à procura livre?
2. **1b (R):** impor às consultas as restrições afirmadas na OWL acrescenta algo à base e a restrições aprendidas dos dados?
3. **3a (AS):** a procura oblíqua livre melhora a base? Este ganho **nunca** se atribui à ontologia.

## 2. Mecanismos (todos desligados por omissão em `AS4Options`)
| Flag | Omissão | Significado |
|---|---|---|
| `oblique` | `"off"` | `"free"` = 3a (trilha AS); `"owl"` = 3b (trilha R). Mutuamente exclusivos |
| `oblique_max_arity` | 3 | nº máximo de variáveis por corte |
| `oblique_max_candidates` | 64 | teto de suportes avaliados por nó, igual em 3a, 3b e controlos |
| `owl_projection` | `False` | 1b (trilha R) |
| `owl_min_coverage` | 0,99 | fração do treino que tem de cumprir um axioma para ele se aplicar (a regra que já existe em `domain_constraints`) |

### 2.1 Cortes oblíquos: 3a e 3b são o mesmo algoritmo e só diferem nos suportes admissíveis
Em cada nó, sobre a amostra de decisão do Original (linhas reais + consultas, rótulos do **oráculo**):
1. **Suportes admissíveis.** 3a: todos os pares e trios. 3b: só pares e trios dentro do mesmo conceito-pai OWL imediato.
2. **Ordem e teto.** Uma regressão logística L1 sobre todas as variáveis ordena-as por |w|. Os suportes ordenam-se pela soma de |w|, e
   ajustam-se os primeiros 64. A ordenação é a mesma nos dois modos.
3. **Ajuste.** Direção da LDA (primeira discriminante) com encolhimento, em unidades padronizadas; pesos arredondados a 2 algarismos
   significativos **antes** de se calcular o ganho. Até 24 limiares, como nos cortes axiais.
4. **Aceitação por MDL.** O corte oblíquo substitui o melhor teste do Original (axial ou m-of-n) só se o ganho de informação for maior **e**
   `N·(IG_obl − IG_orig) > L(obl) − L(orig)`, em bits. `L(obl) = log2(nº de suportes admissíveis) + (k−1)·½·log2 N + log2 24`;
   `L(orig) = Σ por literal (log2 d + log2 24) + log2 n` (o último termo só em m-of-n).
5. O corte oblíquo entra como teste isolado, nunca dentro de um m-of-n. Conta como **k literais** na complexidade.

A OWL dá a 3b um espaço menor, logo um custo `log2(nº de suportes)` menor. É uma vantagem legítima do conhecimento, e os controlos
permutado e aleatório recebem-na igual, porque conservam os tamanhos dos grupos.

### 2.2 Projeção OWL sob OWA (1b)
- **Só contam contradições com o que está afirmado:**
  - intervalo (`rdfs:range` com facetas): valor fora do intervalo;
  - disjunção: a linha cumpre as definições **afirmadas** de duas classes declaradas disjuntas (p. ex. A ≡ ∃x₁.(> t), B ≡ ∃x₂.(> u)).
- **Não restringe:** o que falta, o que não é afirmado, cardinalidades mínimas, e disjunções entre conceitos cuja pertença a linha não
  afirma. Uma disjunção entre *agrupadores de variáveis* (p. ex. `AcidityProfile` e `PhenolicProfile`) não diz nada sobre uma linha.
- **Aplicação:** a consulta violadora é projetada com a menor alteração em unidades padronizadas (intervalo → limite mais próximo;
  disjunção → a variável mais perto do seu limiar recua até ele). Se deixar de cumprir o caminho do nó, é sorteada de novo. Esgotado o teto de
  sorteios do Original, usa-se a consulta sem projeção e conta-se. O nº de consultas ao oráculo não aumenta.
- Os axiomas aplicados, os ignorados (e porquê), as projeções e os recursos ficam na auditoria.

## 3. Calibração do gerador (sementes 5901–5910; nenhum mecanismo envolvido)
Serviu para escolher cenários com espaço para ganho, sem favorecer ninguém. MLP e árvores CART de aproximação, não o TREPAN.

**E1, cortes oblíquos** (5 sementes por linha). «Teto» = a mesma árvore a receber as somas verdadeiras dos conceitos.
| n treino | K | correlação cruzada | fidelidade axial | fidelidade teto | grupos certos pelo Spearman |
|---|---|---|---|---|---|
| 300 | 2 | não / sim | 70,5 / 72,5 | 78,7 / 81,2 | 0 de 8 |
| 300 | 3 | não / sim | 65,3 / 66,8 | 75,2 / 78,7 | 0 de 8 |
| 900 | 2 | não / sim | 73,1 / 73,9 | 84,4 / 86,5 | 0 de 8 |
| 900 | 3 | não / sim | 66,3 / 67,3 | 82,9 / 84,1 | 0 de 8 |

Há **8 a 17 pp** de espaço, e o Spearman não recupera nenhum grupo.

**Um controlo que perde por construção não prova nada.** Como o cenário foi feito para derrotar o Spearman, ganhar-lhe é o esperado. Por isso
entra um controlo convencional mais forte: grupos descobertos nas **derivadas do próprio MLP**. Na calibração (10 sementes por célula) juntou 82–100 % dos pares
de variáveis dos conceitos informativos, embora quase nunca isole o conceito exato (0–0,4 de 3). É ele, e não o Spearman, que decide.

**E2, projeção** (10 sementes por linha). «Teto» = trocar **todas** as consultas inviáveis por viáveis, na raiz.
| n treino | variáveis | axioma | consultas do GMM que violam | ganho-teto em fidelidade: 300 / 1000 consultas (± erro-padrão) |
|---|---|---|---|---|
| 300 | 12 | intervalo | 65 % | +0,0 ± 0,9 / +1,9 ± 1,6 |
| 300 | 12 | disjunção | 44 % | −0,3 ± 0,5 / −0,3 ± 0,4 |
| 300 | 24 | intervalo | 87 % | +1,2 ± 0,9 / +1,5 ± 0,9 |
| 300 | 24 | disjunção | 69 % | −0,1 ± 0,4 / +0,0 ± 0,3 |
| 900 | 12 | intervalo | 65 % | +0,3 ± 0,2 / +0,2 ± 0,2 |
| 900 | 12 | disjunção | 44 % | −0,2 ± 0,2 / −0,3 ± 0,2 |
| 900 | 24 | intervalo | 88 % | +0,3 ± 0,2 / −0,1 ± 0,3 |
| 900 | 24 | disjunção | 69 % | +0,0 ± 0,2 / +0,1 ± 0,2 |

Um primeiro gerador, com fronteiras lineares, também foi testado: ganho-teto entre −0,4 e +0,5 pp. **Conclusão: o GMM gera muitas consultas
inviáveis, mas retirá-las quase não muda a árvore.** Espera-se que 1b dê pouco ou nada. A aproximação só olha para a raiz; nos nós fundos o
efeito pode ser outro, e é isso que E2 mede. Não se procurou um gerador em que 1b ganhasse.

## 4. Cenários
Treino de n linhas, avaliação em 5000 linhas independentes, oráculo O2 (`optimized_acc`) congelado e igual para todos os braços de uma execução.
Ruído de rótulo de 5 %. A sequência aleatória depende da semente e da configuração.

**E1 — conceitos invisíveis à correlação.** 24 variáveis em 8 conceitos OWL de 3.
- Cada conceito vale uma soma ponderada `c_g = a_g·x_g`, com sinais e pesos aleatórios. Dentro do conceito, a correlação é zero.
- A classe resulta de uma **interação** entre três conceitos: K=2: se c₀>0 decide o sinal de c₁, senão o de c₂. K=3: classes 0/1 no primeiro ramo e 1/2
  no segundo. Os outros 5 conceitos são ruído.
- Grelha: n ∈ {300, 900} × K ∈ {2, 3} × correlação cruzada ∈ {não, sim}. Com «sim», variáveis de conceitos **diferentes** têm ρ = 0,6, para o
  Spearman apontar para grupos errados. 8 configurações × sementes 8101–8110 = **80 execuções**.

**E2 — restrições afirmadas na OWL.** Variáveis uniformes, com escala e posição próprias.
- *Intervalo:* cada variável tem o seu intervalo declarado. *Disjunção:* pares de variáveis nunca ambos acima do limiar, declarados como
  classes disjuntas. Classe: `(x₀ > 0,2 xor x₂ > −0,2) ou x₄ > 0,6`, em unidades padronizadas ao intervalo [−1, 1].
- Grelha: n ∈ {300, 900} × variáveis ∈ {12, 24} × axioma ∈ {intervalo, disjunção}. 8 × sementes 8201–8210 = **80 execuções**.

**E3 — dados reais DEV.** iris, wine, breast_cancer e digits × 5 sementes, com o mesmo T₁/H e oráculo aninhado da 4.1-b. Unidades já observadas:
nunca confirmatórias. **UCI intocadas.**

As ontologias de E1 e E2 são ficheiros **OWL reais**, carregados e verificados pelo HermiT, não grupos programáticos.

**1b não tem onde atuar em E3.** Nenhuma das OWL de `validation/benchmark/ontologies/` declara intervalos, e as disjunções que têm são entre
agrupadores de variáveis. O resultado correto é `O_gmm + 1b ≡ O_gmm` (estado S2), e isso prova-se com um teste, não com uma campanha.

## 5. Braços
| Braço | Trilha | Cenários |
|---|---|---|
| MLP, C4.5, TREPAN Original | baselines congelados | todos |
| `O_gmm` | base equivalente | todos |
| `+3a` | AS | E1, E3 |
| `+3b` | **R** | E1, E3 |
| `+3b` permutada (acoplada; 3 em E1, 1 em E3) e aleatória | controlo | E1, E3 (só permutada) |
| `+3b` com grupos por Spearman | controlo convencional | E1 |
| `+3b` com grupos pelas derivadas do MLP | controlo convencional **forte** | E1, E3 |
| `+1b` | **R** | E2 |
| `+1b` permutada (acoplada, 3) | controlo | E2 |
| `+1b` com restrições aprendidas do treino (mínimo/máximo; quadrantes vazios com contagem esperada ≥ 5) | controlo convencional | E2 |

As consultas ao MLP para as derivadas contam-se à parte e reportam-se. Se a permutada falhar a cobertura de 99 % em todos os axiomas, o controlo fica
igual a `O_gmm`: diz-se, e o contraste deixa de contar como prova adicional.

## 6. Hipóteses (fixas)
Unidade = execução; as 8 configurações são estratos com peso igual; t com erro-padrão estratificado, 72 graus de liberdade. **Suportada ⇔ limite
inferior unilateral a 95 % > 0 em Δaccuracy e em Δfidelidade.** Em cada família, cada hipótese só se testa se a anterior passar.

| Família | Ordem | Contraste | Se passar, pode afirmar-se |
|---|---|---|---|
| **3b** (E1) | B1 | − permutada (média de 3) | usa o conteúdo da ontologia |
| | B2 | − `O_gmm` | melhora a base equivalente |
| | B3 | − aleatória; − Spearman (ambos) | supera grupos sem conhecimento e a correlação |
| | **B4** | − grupos pelas derivadas do MLP | **acrescenta algo à engenharia convencional forte** |
| | B5 | − `+3a` | a restrição da OWL vale mais do que procurar livremente |
| **1b** (E2) | P1 | − `O_gmm` | melhora a base equivalente |
| | P2 | − permutada (média de 3) | usa o conteúdo da ontologia |
| | P3 | − restrições aprendidas | acrescenta algo à engenharia convencional |
| **3a** (E1) | A1 | − `O_gmm` | melhora o sistema (**não** a ontologia) |

- Efeito mínimo de interesse: **2 pp** em E1 e **1 pp** em E2 (o teto da §3 torna 2 pp irrealista).
- São três famílias para três decisões diferentes, cada uma a 5 %. Não há correção entre famílias, e o relatório di-lo.
- **E3:** não-inferioridade a `O_gmm` (limite inferior do IC 95 % bootstrap sobre os 4 datasets > −1 pp em ambas). Só 4 unidades: potência baixa.
- **Potência** (simulação, 80 execuções, correlação 0,5 entre métricas). O desvio-padrão por estrato no P3-v2 foi 2,8–4,1 pp.

| Efeito real | DP 3,3 | DP 4,0 | DP 6,0 |
|---|---|---|---|
| 1,0 pp | 0,76 | 0,58 | 0,27 |
| 1,5 pp | 0,98 | 0,92 | 0,58 |
| 2,0 pp | 1,00 | 0,99 | 0,84 |
| 3,0 pp | 1,00 | 1,00 | 0,99 |

- **Descritivo:** por configuração e por fator; nós, literais e nº de cortes oblíquos; quantos suportes escolhidos coincidem com um conceito
  verdadeiro; `MLP ≥ Reloaded`; e as cinco condições da hierarquia (com `O_gmm+3b` como Reloaded), com os estados de `core/hierarchy_contract.py`
  sobre **todas** as unidades.

## 7. Consequências (fixas)
| Resultado | Consequência |
|---|---|
| B1–B4 suportadas, com médias ≥ 2 pp em B2, e E3 não inferior | 3b entra no Reloaded v4. Afirma-se ganho ontológico além da engenharia convencional, **neste cenário sintético** |
| B1–B3 sim, B4 não | 3b fica disponível, desligada. Afirma-se só que usa a ontologia, **não** que supera a engenharia convencional |
| B1 ou B2 não | 3b fica desligada e não segue para a 4.2 |
| B4 sim, B5 não | reporta-se que a procura livre chega ao mesmo; o valor da OWL fica na interpretação, não no desempenho |
| A1 suportada e E3 não inferior | 3a entra na base `O_sel` da 4.2, para **os dois** lados da comparação |
| P1–P3 suportadas | 1b entra no Reloaded v4 quando a OWL afirma restrições |
| P1 não | 1b fica desligada. Se o limite superior for < 1 pp em alguma métrica, conclui-se que o efeito relevante está excluído neste cenário |
| E3 inferior, ou sem conseguir excluir −1 pp | o mecanismo não entra na base, mesmo que ganhe no sintético |

Inconclusivo reporta-se assim. **Não se acrescentam sementes.**

## 8. Antes de qualquer campanha (portas, por esta ordem)
1. **Equivalência** (tudo com igualdade exata de árvore, regras, consultas ao oráculo e previsões):
   - flags desligadas ≡ `main`: v1, v2, v3.4.3, Original, C4.5, MLP e FrozenOracle, com `equivalence_report.py` e hashes; `core/trepan_original.py` sem
     alterações;
   - `O_gmm` ≡ o `O_gmm` gravado na 4.1-b;
   - 3b e 1b **sem ontologia, com ontologia rejeitada ou sem estrutura aplicável ≡ `O_gmm`** (S0–S2), incluindo 1b nas 4 OWL reais;
   - 3b com um só conceito que contém todas as variáveis ≡ 3a (prova de que só mudam os suportes).
2. **Corretude:** testes do ajuste, da regra MDL à mão, da OWA (o não afirmado não restringe), e das projeções (nunca saem do caminho nem do intervalo).
3. **Consumidores:** uma pesquisa encontrou leituras de `.feature`/`.threshold` em 11 módulos do núcleo e 4 da GUI (a confirmar um a um); esse código
   supõe uma variável por literal. Cada um que possa receber uma árvore v4 é testado com um corte oblíquo (exportação, regras, explicações, imagem, serialização).
4. **Agnosticismo** e suíte completa; CI 6/6.
5. **Custo:** 1 unidade digits (semente 42) com todos os braços de E3, e 1 execução de E1 (semente 8199) e de E2 (8299). **Só se leem tempo por braço e RAM
   máxima**, nunca métricas.
   - Referência da 4.1-b: 85 min e 1,1 GB numa unidade digits.
   - Paro e trago-te os números se um processo passar de **4 GB**, se a unidade digits passar de **3 h**, ou se a estimativa total passar de **24 h** com 4
     processos. Nada se reduz em silêncio.
6. **Congelar** código e pré-registo por hash. **Lançar só com a tua ordem**, por esta sequência: E1, E3, E2.

## 9. Limites e proibições
- E1 e E2 mostram o que acontece **quando a ontologia é a estrutura real**. Não demonstram ganho em dados reais; E3 tem só 4 datasets já vistos.
- Em digits, os conceitos da OWL são regiões grandes da imagem: a restrição de 3b é fraca e o teto de 64 suportes domina. Não se espera ganho aí.
- Sem mudar parâmetros, sementes, grelhas ou critérios depois de ver resultados; sem análises intermédias; sem rótulos reais no extrator; sem o teste em
  escolhas; sem criar ou alterar ontologias dos datasets reais para dar trabalho a 1b.
- Execução que falhe repete-se igual; se voltar a falhar, conta como em falta, sem substituição.

## 10. Decisões (aprovadas em 2026-12-23)
- **D41c-a.** 3a e 3b como o mesmo algoritmo, com o mesmo teto (64), a mesma ordenação e a aceitação MDL da §2.1.
- **D41c-b.** O controlo pelas derivadas do MLP (B4), e não o Spearman, decide se a ontologia acrescenta algo.
- **D41c-c.** Semântica OWA e projeção com a menor alteração da §2.2.
- **D41c-d.** Manter E2 apesar do teto baixo, com efeito mínimo de 1 pp e em último lugar. Alternativa: implementar 1b só com testes, sem campanha.
- **D41c-e.** 1b sem campanha em dados reais, porque as OWL existentes não têm restrições aplicáveis e não se criam agora.
- **D41c-f.** Grelhas, sementes, três famílias a 5 % e a tabela de consequências da §7.
- **D41c-g.** Limites de custo da §8.5.

## 11. Esclarecimentos de implementação (fixados antes de qualquer execução contada)
1. **Ordenação L1.** Regressões logísticas L1 um-contra-todos (`liblinear`, C = 0,1), variáveis padronizadas pelo treino completo; importância = Σ|w| sobre as
   classes. Empate na soma: menos variáveis primeiro, depois ordem lexicográfica.
2. **Escolha entre oblíquos.** Fica o de maior `N·IG − L(obl)`; só esse se compara com o teste do Original. Se o Original não encontrar teste, o nó não se divide.
3. **Encolhimento da LDA:** `k/(N+k)`. **Pesos:** o maior vale 1 em módulo. Colunas constantes ou com valores não finitos ficam fora dos suportes.
4. **Projeção.** Uma consulta corrigida que saia do caminho é sorteada de novo até 8 rondas (não o teto inteiro do Original, por custo); depois fica o sorteio
   inicial, contado em `left_unprojected`. Nas variáveis discretas usa-se o valor observado admissível mais próximo. Classe definida só por
   `subClassOf` (condição necessária) não restringe.
5. **Controlo aleatório.** Numa ontologia que só particiona variáveis, «permutada» e «aleatória» têm quase a mesma lei. A diferença é que a permutada exige retenção de
   pares ≤ acaso e a aleatória não. B3 traz por isso pouca informação além de B1 nessa parte.
6. **Permutada de 1b.** Sem pontos fixos e sem conservar pares disjuntos. Como as variáveis têm escalas próprias, muitos axiomas permutados falham a cobertura
   de 99 % ou nunca se ativam: o relatório mostra quantos ficaram ativos.
7. **Restrições aprendidas (P3).** Num ensaio de geração (semente 8299, sem ajustar árvores) o controlo recuperou todos os intervalos e pares disjuntos declarados. Tal como
   no P3-v2, é de esperar que iguale a ontologia; se igualar, diz-se.
8. **Derivadas do MLP:** diferenças centrais de 0,1 desvios-padrão em `predict_proba`, nas linhas de treino; agrupamento de ligação média em 1 − |cosseno|, com tantos
   grupos quantos os conceitos da OWL.
9. **Nomes.** O quality gate rejeita nomes genéricos (`x00`). As variáveis de E1/E2 têm nomes fictícios de equipamento industrial; o gate não foi alterado.
10. **E3.** Cada braço ajusta-se em T₁ (decisão, em H) e no treino completo (teste, só descritivo e para os estados da hierarquia).
11. **Consumidores (§8.3).** Recebem árvores v4 e tratam cortes oblíquos: `core/benchmark/structure.py`, `core/tree_build_report.py`,
    `core/semantic_coherence.py` e `gui/tree_viz/model.py`. A contagem do pré-registo não incluía `counterfactuals/global_rules.py`: recusa-os com erro explícito, porque o
    suporte a contrafactuais oblíquos não faz parte da 4.1-c. Os restantes leem árvores de outros algoritmos (C4.5, sklearn, Reloaded histórico, tuning do Original).
