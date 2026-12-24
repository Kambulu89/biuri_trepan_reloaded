# Pré-registo DEV 4.2 — folhas v2 (4), conceitos do MLP (5a) e combinação acumulada sobre O_gmm + 3a/3b

Estado: **APROVADO pelo utilizador em 2026-12-23** e **congelado por hash em 2026-12-24** (`PREREGISTO_V4_42.sha256`; D42-a a D42-h, com F1 a 30 sementes por configuração; a proposta tinha 10). A mudança fez-se antes de
qualquer execução, só com a variabilidade da 4.1-c. Os módulos estão escritos e testados, atrás de flags desligadas. **Nenhuma campanha
correu** e nenhuma métrica de desempenho destes mecanismos foi lida. Os pilotos (semente 9001) só leram tempos, RAM e contagens de ativação.
Plano: `PLANO_AS_TREPAN_V4.md`, Fase 4.2. Entrada: 4.1-c (3b suportada no sintético; 3a entra na base dos **dois** lados; 1b desligada).

## 0. O que já se sabia e mudou o desenho
1. **A 5a já foi quase testada.** O controlo forte B4 da 4.1-c eram grupos descobertos nas derivadas do MLP, e ainda recebiam da OWL o nº de
   conceitos. Diferença para a procura livre 3a (accuracy / fidelidade, pp): E1 **+0,83 [−0,07; 1,73] / −0,02 [−0,37; 0,32]**; breast_cancer
   −0,19 / −0,56; digits −1,13 / −1,01; iris 0 / 0; wine +1,18 / −1,18. Espera-se que a 5a acrescente pouco ou nada à 3a.
2. **A regra «usar a 5a quando z < 2» deitaria fora boas ontologias.** Nas ontologias **corretas** de E1, z < 2 em 40 de 40 (média −0,74): z mede
   a correlação, e em E1 os conceitos não se leem nela. A 5a entra como origem adicional e **nunca substitui a OWL**; z só se reporta.
3. **3a e 3b excluíam-se.** Como a 3a tem de estar nos dois lados, o Reloaded passa a usar `free+owl` contra a base `free`. O ganho da
   ontologia a esperar é o de B5 (+3,59 / +0,36 em E1), **não** o de B2 (+18,91 / +9,71), que inclui o efeito dos cortes oblíquos.
4. **Folhas v1 e `O_soft(0,5)`**, na campanha multi-seed (accuracy / fidelidade, pp): folhas +0,75 / +0,50 em r1:1, 0 em r4:1 e r9:1 (a E5 desliga-as) e
   −0,10 / +0,30 no real; `O_soft(0,5)` 0,00 / +0,93, +0,57 / +0,62 e +0,82 / +0,08. São efeitos pequenos.

## 1. Perguntas
1. **Folhas v2:** melhoram a base onde a v1 atua, e desbloqueiam multiclasse e desequilíbrio sem perder balanced accuracy?
2. **`O_soft(0,5)`:** acrescenta algo à combinação?
3. **5a:** acrescenta algo à procura livre? Nunca se atribui à ontologia.
4. **OWL:** o ganho de 3b mantém-se sobre a base completa, com a 3a dos dois lados?

## 2. Mecanismos (desligados por omissão em `AS4Options`)
| Flag | Omissão | Significado |
|---|---|---|
| `sparse_leaf` | `"off"` | `"v2"` liga as folhas v2 (não ontológico) |
| `leaf_min_class_support` / `leaf_prior_correction` / `leaf_guard_ratio` | 5 / `True` / 3,0 | parâmetros fixos da v2 |
| `oblique` | `"off"` | passa a aceitar também `"mlp"`, `"free+owl"` e `"free+mlp"` |

`O_soft(0,5)` não é uma flag nova: é o parâmetro `hybrid_gain_eta0=0.5` que o Original já tem.

### 2.1 Folhas v2 (`core/v4/sparse_leaf_v2.py`)
Parte da v1 (v3.4.2: mínimo de 30 linhas reais e 10 por classe, sem podar para constante). A referência é **sempre o oráculo**, nunca os rótulos reais.
- **`K_ef`:** classes com ≥ 5 linhas reais no nó, segundo o oráculo. O limiar passa de `max(30, 10·K)` para `max(30, 10·K_ef)`; nunca é mais exigente.
- **Correção de prior:** desloca as constantes do modelo da folha até as frequências de decisão coincidirem com as do oráculo. Só fica se a
  concordância fora do fold subir.
- **Guarda (substitui a E5):** se o desequilíbrio do oráculo no treino for ≥ 3:1, cada folha linear só fica se nem a BA nem a concordância com o
  oráculo, fora do fold, descerem face à árvore base. Senão, a subárvore é reposta.
- **Paga oblíquos:** o custo em bits conta os k literais do corte.

### 2.2 Várias origens de cortes e conceitos do MLP (`oblique_splits.py`, `concept_discovery.py`)
- `free+X`: cada origem tem o seu teto de 64 suportes e paga `log2(nº de suportes da origem)` mais 1 bit por haver duas origens. OWL, permutada e MLP
  pagam o mesmo. Uma só origem é exatamente a 4.1-c.
- **Sem grupos utilizáveis, `free+owl` e `free+mlp` são exatamente `free`** (contrato EQ, S0–S2).
- O ganho do corte oblíquo usa o critério que a árvore estiver a usar; com `O_soft`, o mesmo ganho híbrido do Original.
- **5a:** diferenças centrais (0,1 DP) nas probabilidades do MLP, só no treino; agrupamento por 1 − |cos|; nº de grupos pela silhueta; se duas metades do
  treino não concordarem (ARI < 0,5), não há conceitos. As consultas contam-se à parte. Marcado `ontological = False`.

### 2.3 Professor híbrido (5b, `hybrid_teacher.py`): experimento separado
`T_H` = MLP de referência + MLP que também vê um resumo por conceito OWL. Pesos escolhidos em validação interna do treino; sem ganho, `T_H` é a
referência. Tem `oracle_id` próprio, fidelidade contra si próprio, e **nunca entra na hierarquia**. Não é uma flag de `AS4Options`. **Não corre nesta campanha.**

### 2.4 GUI (5c)
Caixa «Enriquecimento semântico (OWL)», desligada, só ativa em SCIENTIFIC / BENCHMARK; o mesmo que `--semantic-enrichment` na CLI. O texto avisa que, com
evidência forte, o oráculo muda para **todas** as árvores e a fidelidade deixa de ser comparável com a de execuções sem a opção. Não faz parte da campanha.

## 3. Cenários (oráculo O2 congelado, igual para todos os braços de uma execução; avaliação sintética em 5000 linhas independentes)
| | Conteúdo | Execuções |
|---|---|---|
| **F1** | gerador E1 da 4.1-c, sem alterações: n {300, 900} × K {2, 3} × correlação cruzada {não, sim}; sementes **8301–8330** | 240 |
| **F2-eq** | gerador da multi-seed (`make_unit`), r1:1: n {400, 1200} × K {2, 3, 6}; sementes **8401–8420** | 120 |
| **F2-des** | o mesmo, r {4, 9}: n {400, 1200} × K {2, 3}; sementes **8401–8410** | 80 |
| **F3** | iris, wine, breast_cancer, digits × 5 sementes; já observados, nunca confirmatórios | 20 |

**Precisões fixadas ao escrever o executor, antes de qualquer execução contada:**
- **F3 decide-se em H, dentro do treino.** Todos os braços, baselines, oráculo e tuning treinam só em T₁ (75 % do treino) e avaliam-se em H, com a mesma divisão T₁/H da
  4.1-c. O teste externo nunca é avaliado, porque F3 serve para decidir se um mecanismo entra. A hierarquia de F3 é, por isso, também em H.
- **F2** é uma só amostra de n + 5000 linhas do gerador, baralhada; as primeiras n treinam. A sequência aleatória depende da semente e da configuração.
- z calcula-se em F1 e F3, nas linhas de treino, e só se reporta.

F2 não tem ontologia, por isso só responde às perguntas 1 e 2. **UCI intocadas.** E1 foi construído para ter conceitos que contam: a pergunta 4 responde-se **nesse cenário**.

## 4. Braços
| Braço | Composição | Cenários |
|---|---|---|
| MLP, C4.5, TREPAN Original | baselines congelados | todos |
| `g` | `O_gmm` | todos |
| `g3a` | + 3a | todos |
| `g3a_s` | + 3a + `O_soft` | todos |
| `g3a_l` | + 3a + folhas v2 | todos |
| **`base`** | + 3a + `O_soft` + folhas v2 (**combinação acumulada**) | todos |
| `base_v1` | `base` com folhas v1 e E5 | F2, F3 |
| **`R`** | `base` com `free+owl` | F1, F3 |
| `R_perm` | `base` com `free+owl` permutada (3 em F1, 1 em F3) | F1, F3 |
| `R_mlp` | `base` com `free+mlp` (5a) | F1, F3 |
| `r3b` | `g` + `free+owl`, contra `g3a`: a ontologia sem os outros mecanismos | F1, F3 |

A sequência acumulada é `g → g3a → g3a_s → base`. Como estão as quatro combinações de `O_soft` e folhas, a configuração que sair das regras da §6 é sempre uma já medida.

## 5. Hipóteses (fixas)
Unidade = execução; estratos com peso igual; t com erro-padrão estratificado. **Suportada ⇔ limite inferior unilateral a 95 % > 0 em Δaccuracy e
em Δfidelidade.** Dentro de cada família, uma hipótese só se testa se a anterior passar. Entre famílias não há correção, e o relatório di-lo.

| Família | Ordem | Contraste | Cenário |
|---|---|---|---|
| **Folhas** | L1 | `base` − `g3a_s` | F2-eq |
| | L2 | `base` − `g3a_s`: balanced accuracy não inferior (−1 pp) e Δfidelidade > 0 | F2-des |
| | L3 | `base` − `base_v1`: a v2 acrescenta algo à v1 | F2 (tudo) |
| **`O_soft`** | S1 | `base` − `g3a_l` | F2 (tudo) |
| **Ontologia** | R1 | `R` − `R_perm` (média de 3) | F1 |
| | R2 | `R` − `base` | F1 |
| | R3 | `R` − `R_mlp` | F1 |
| **5a** | C1 | `R_mlp` − `base` | F1 |

**F3:** não-inferioridade (limite inferior do IC 95 % bootstrap sobre os 4 datasets > −1 pp em ambas as métricas) de `base` a `g3a_s`, de `base` a `g3a_l`, de `R` a
`base` e de `R_mlp` a `base`. Só 4 unidades: potência baixa.

**Potência** (aproximação normal; desvios-padrão por estrato da multi-seed e da 4.1-c, medidos sobre outra base):
| Contraste | DP acc / fid | Execuções | 0,75 pp | 1,0 pp | 1,5 pp |
|---|---|---|---|---|---|
| L1 | 3,6 / 2,9 | 120 | 0,65 | 0,9 | > 0,99 |
| S1 | 4,5 / 4,8 (r1:1); 2,4 / 2,3 (r4 e r9) | 200 | 0,9 | > 0,99 | > 0,99 |
| R2 | 4,2 / 1,6 | 240 | 0,87 | 0,98 | > 0,99 |

Em R2 o ponto fraco é a **fidelidade**: em B5 o efeito foi só +0,36 pp. Reamostrando os blocos de E1 da 4.1-c (240 execuções), a potência é:
| Efeito face à 4.1-c | R2 | R1, R2 e R3 em cadeia |
|---|---|---|
| igual | 0,97 | 0,96 |
| 25 % menor | 0,84 | 0,78 |
| 50 % menor | 0,54 | 0,38 |

Supõe que o efeito se mantém sobre a base completa e com duas origens de cortes, o que não foi medido. Na 4.1-c o ganho concentrou-se em n = 300 e foi quase
nulo com n = 900 e K = 3; as configurações mantêm-se todas.

**Descritivo:** efeito acumulado por passo; por configuração; nós, literais e parâmetros; folhas lineares, bloqueadas por suporte, rejeitadas pela guarda e
corrigidas; origem dos cortes; z; consultas da 5a; `r3b` − `g3a`; `MLP ≥ Reloaded`; e as cinco condições da hierarquia conjunta sobre **todas** as unidades de F1 e F3.

## 6. Consequências (fixas)
| Resultado | Consequência |
|---|---|
| L1 suportada e F3 não inferior | folhas v2 entram na base v4, nos **dois** lados |
| L1 sim, L2 não | entram só com desequilíbrio < 3:1; acima, ficam desligadas, como na E5 |
| L1 não | folhas v2 ficam disponíveis, desligadas |
| L3 não | não se afirma que a v2 supera a v1 |
| S1 suportada e F3 não inferior | `O_soft(0,5)` entra na base v4, nos dois lados; senão, fica desligado |
| R1–R3 suportadas e F3 não inferior | o ganho ontológico mantém-se sobre a base completa, **neste cenário sintético** |
| R1 ou R2 não | 3b mantém o estado da 4.1-c; reporta-se que sobre a base completa não ficou demonstrado |
| C1 suportada e F3 não inferior | 5a disponível como opção sem ontologia, desligada por omissão e marcada não ontológica |
| C1 não | 5a fica só como controlo forte |
| F3 inferior, ou sem excluir −1 pp | o mecanismo não entra, mesmo que ganhe no sintético |

As famílias L e S decidem-se só com braços sem ontologia. Se a base que daí sair não for `base`, R1–R3 continuam a ser o teste principal e não se escolhe outro
par depois de ver os resultados. **Não se acrescentam sementes, não há análises intermédias e nada muda depois de ver resultados.**

## 7. Custo
Pilotos com a semente 9001 e a máquina partilhada. Só tempos, RAM e contagens, na árvore `g3a_s`:

| Caso | MLP | Árvore + folhas | Folhas lineares v1 → v2 | Guarda da v2 |
|---|---|---|---|---|
| F1, n = 300, K = 3 | 123 s | 10 s | 3 → 3 | inativa |
| wine | 12 s | 3 s | 3 → 3 | inativa |
| r1:1, n = 600, K = 3 | 148 s | 18 s | 3 → 3 | inativa |
| r4:1, n = 600, K = 2 | — | 29 s | **0 (E5) → 10** | rejeitou 5 |
| digits, K = 10 | 415 s | 109 s | **5 → 10** (bloqueadas 74 → 68) | inativa |

- **A v2 só difere da v1 com desequilíbrio ou com muitas classes.** Em digits o desbloqueio é parcial: 68 folhas continuam sem 30 linhas reais, e esse mínimo não
  se baixa. Espera-se que L3 venha sobretudo de F2-des e de K = 6.
- RAM máxima observada: 0,5 GB. A 5a encontrou conceitos em F1 (6 grupos); em wine e em r1:1 a partição foi instável, e o braço ficou igual a `free`.
- A estimativa inicial, 12 a 17 h, vinha dos tempos da 4.1-c. O piloto abaixo substitui-a.

**Piloto de custo com todos os braços** (executor da campanha, semente 9001, só tempo e RAM; até 4 processos em paralelo):

| Unidade | Tempo | MLP | Árvores v4 | RAM |
|---|---|---|---|---|
| F1 (300, K 2, c0) | 1014 s | 115 s | 397 s | 0,27 GB |
| F1 (300, K 3, c0) | 952 s | 168 s | 338 s | 0,29 GB |
| F1 (900, K 3, c1), duas medições | 1204 e 906 s | 338 e 255 s | 337 e 281 s | 0,28 GB |
| F2 (400, 1:1, K 2) | 1093 s | 123 s | 295 s | 0,53 GB |
| F2 (400, 4:1, K 3) | 1015 s | 148 s | 146 s | 0,35 GB |
| F2 (1200, 9:1, K 3) | 1198 s | 264 s | 359 s | 0,53 GB |
| F2 (1200, 1:1, K 6), duas medições | 3303 e 2876 s | 548 e 498 s | 546 e 476 s | 0,49 GB |
| iris | 86 s | 13 s | 11 s | 0,16 GB |
| digits, amostrador antigo → atual | 12 374 → **8001 s** | 452 → 553 s | 8591 → 3668 s | 1,75 → 1,44 GB |

- **A máquina está cerca de 3 a 5 vezes mais lenta por unidade do que na 4.1-c**, em parte porque há mais braços. O resto do tempo é o tuning do Original e o C4.5, que estão congelados.
- O amostrador GMM calculava uma matriz d×d por linha candidata. Agora agrupa por componente e só completa as linhas aceites, com os mesmos bytes e o mesmo
  fluxo aleatório: 0 diferenças em 160 sorteios e em 5 unidades da 4.1-c refeitas (565 campos, incluindo digits).
- **Estimativa revista: ~160 h de processo, ou seja, ~40 h com 4 processos** (36 a 44 h). F1 ~70 h, F2 ~77 h, F3 ~13 h, das quais 11 h são as 5 unidades digits. As
  configurações não medidas estimam-se pela razão entre este piloto e as campanhas anteriores; F2 com n = 400 e K = 6 é a mais incerta.
- Pela ordem F1, F2, F3, os digits ficam sozinhos no fim (um de cada vez): ~48 h. Com `--heavy-first`, que lhes dá uma vaga desde o início, ficam ~40 h.
- **O limite de 24 h da §8.3 é ultrapassado; o de 4 GB não.** Como a §8.3 manda, a campanha não se lança sem nova decisão do utilizador. O limite de horas é uma
  opção do executor (`--max-hours`, 24 por omissão). Nenhuma das opções muda unidades, sementes, braços ou critérios.
- Execução: um processo novo por unidade, no máximo **uma unidade digits de cada vez**, e cada unidade concluída guardada num ramo de resultados.

## 8. Antes de lançar (por esta ordem)
1. Executor e relatório `v4_42`, testados com dados fabricados **e** com um bruto real do piloto (na 4.1-c a forma inventada escondeu um erro).
2. Equivalência: flags desligadas ≡ `main`; `g` e `g3a` ≡ a 4.1-c gravada. Suíte, agnosticismo e CI 6/6.
3. Piloto de custo de todos os braços: 1 execução de F1 e de F2 e 1 unidade digits, com a semente 9001. **Só tempo e RAM.** Paro e trago-te os números se um processo
   passar de 4 GB ou a estimativa total passar de 24 h com 4 processos.
4. Congelar código e pré-registo por hash. **Lançar só com a tua ordem**, pela sequência F1, F2, F3.

## 9. Decisões aprovadas
- **D42-a.** 5a como origem adicional (`free+mlp`), nunca em vez da OWL, e z só reportado (muda a regra «z < 2» do plano).
- **D42-b.** Reloaded = `free+owl` contra base `free`, com permutada e MLP a pagar os mesmos bits.
- **D42-c.** Folhas v2 como na §2.1, com a guarda no lugar da E5.
- **D42-d.** Cenários e sementes da §3 (460 execuções; F2 com K = 6 para testar `K_ef`).
- **D42-e.** Decidir folhas e `O_soft` pelo que acrescentam à combinação completa, e não pela ordem em que entram.
- **D42-f.** Hipóteses, margem de 1 pp e consequências das §5 e §6.
- **D42-g.** 5b fora desta campanha; se o quiseres medir, terá pré-registo próprio.
- **D42-h.** Limites de custo da §8 e sequência F1, F2, F3.
