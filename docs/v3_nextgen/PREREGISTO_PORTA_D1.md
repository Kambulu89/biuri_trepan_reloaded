# Pré-registo — Validade da porta D1 e atribuição ontológica do AS-TREPAN (diagnóstico DEV)

Estado: **PROPOSTA para revisão. Não aprovada, nada executado.** Este commit fixa o desenho antes de qualquer execução.
Tudo é DEV (`observed_only`). Os datasets reais aqui usados já foram vistos e nada aqui é confirmatório. O desenho que sair deste diagnóstico
congela-se numa emenda e confirma-se noutro pré-registo, em datasets nunca vistos (UCI).

**Nada em `core/` nem `gui/` muda.** As variantes da porta são calculadas por um executor em `validation/benchmark/`, que reutiliza as
mesmas funções congeladas (`fidelity_sample`, `fold_record_d1`, `lcb_decision`, `gate_folds`, `alignment_eligibility`). O AS-TREPAN v3.4.3
e todos os baselines ficam como estão.

## 0. Transparência — o que já foi visto e motivou este documento
Fonte: campanha multi-seed η₀ × LL (`results/multiseed_osoft/`, commit 8c74723; Oracle O2; 80 execuções). As tabelas abaixo saem só dos brutos.

**E1 — A fidelidade medida na porta não é a fidelidade do teste.**
- A porta D1 mede Δfid em `S_k`: 5·n_val pontos sorteados do `FeatureDistributionModel` do TREPAN, que é **marginal** (features
  independentes) e por isso ignora as correlações entre features.
- Nesses pontos, a fidelidade dos dois braços fica muito abaixo da fidelidade nas linhas reais de teste:

  | Dataset | fid em `S_k` (porta, R / F) | fid no teste (AS-TREPAN) |
  |---|---|---|
  | breast_cancer | ≈ 74 / 68 % | ≈ 94 % |
  | wine | ≈ 65 / 64 % | ≈ 92 % |
  | digits | ≈ 33 / 32 % | ≈ 84 % |

- `S_k` mede a concordância com o MLP fora da variedade dos dados, onde o MLP extrapola, e não onde está o teste.

**E2 — Nas 5 aceitações, a porta sobrestima o ganho.**

| Unidade | Δacc porta | Δfid porta | Δacc teste (AS − F) | Δfid teste (AS − F) |
|---|---|---|---|---|
| bc s11 | −0,2 | +6,0 | −0,7 | −0,7 |
| bc s42 | +1,2 | +6,5 | +2,1 | +0,7 |
| bc s123 | +2,4 | +4,9 | 0,0 | −2,8 |
| bc s2024 | +1,6 | +8,1 | +2,1 | +3,5 |
| wine s2024 | +1,5 | +6,9 | −2,2 | −2,2 |
| **média** | **+1,3** | **+6,5** | **+0,3** | **−0,3** |

  A decisão é dominada pelo termo Δfid(`S_k`).

**E3 — A referência da porta não é a referência da hierarquia.**
- A porta compara o candidato com F = `O_soft+LL` (o «Original equivalente» da v3.2, P1). Quando rejeita, a saída é F.
- A hierarquia conjunta mede-se contra o TO. Na campanha multi-seed, F não é melhor do que o TO em média (A1 e A3 não suportadas, A4 suportada).
- Nas 5 aceitações, o AS-TREPAN nunca supera o TO em accuracy no teste (wine s2024 à parte, que é `HIERARCHY_INFEASIBLE`).

**E4 — O sintético anterior não testa o mecanismo ontológico.**
- Nos sintéticos `make_classification`, a ontologia é feita de 8 blocos de 5 features consecutivas, que não correspondem à estrutura de
  correlação dos dados.
- Só 11 de 60 execuções foram elegíveis (z ≥ 2) e a porta aceitou 0.
- Esse conjunto é, na prática, um controlo negativo. Falta um **controlo positivo**: dados em que os grupos da ontologia são de facto a
  estrutura latente.

**E5 — Não se conhece o desempenho do candidato quando a porta rejeita.**
- Os brutos não registam o candidato Reloaded nas execuções rejeitadas.
- Por isso não se pode medir a taxa de falsos negativos da porta nem calibrar a estimativa.

**E6 — Tensão com o contrato de equivalência.**
- Quando a ontologia é rejeitada ou não elegível, o AS-TREPAN devolve `O_soft+LL`, que contém dois mecanismos **não ontológicos** (η₀ = 1 e LL).
- O CLAUDE.md §2b pede que, sem ganho ontológico, o Reloaded seja ≡ Original.
- Isto não foi testado como violação (o desenho v3.2/v3.4 foi aprovado assim), mas é uma escolha a rever: ver D-b.

## 1. Perguntas
- **Q1 — Validade da medida.** A estimativa da porta (média das dobras de Δacc e Δfid) prevê o ganho realizado fora da amostra? A fidelidade
  em linhas reais de validação prevê melhor do que a fidelidade em `S_k`?
- **Q2 — Discriminação.** As execuções aceites têm ganho realizado maior do que as rejeitadas?
- **Q3 — Atribuição ontológica (Nível 1).** O candidato com a ontologia verdadeira ganha aos mesmos mecanismos com a ontologia permutada e com
  grupos aleatórios? Num controlo positivo isso deve acontecer, se o mecanismo funcionar.
- **Q4 — Referência.** Que estados da hierarquia resultam se a porta comparar com o TO e recuar para o TO (G2)?

## 2. Unidades (fixas)
**Reais (DEV, já vistos).** iris, wine, breast_cancer, digits × master seeds 42, 7, 123, 2024, 11 = **20 execuções**.
- OWL do registo, Oracle O2 (`optimized_acc`), holdout de teste de 25 %, `as_trepan_config`.
- iris foi sempre não elegível; fica como registo de estado.

**Sintético com estrutura latente (controlo positivo, novo).** n ∈ {400, 1200} × r ∈ {1, 4} × K ∈ {2, 3} = 8 configurações × seeds 201–205
= **40 execuções**. Gerador fixo, em `validation/`:
- G = 8 grupos × 5 features = 40 features.
- z ~ N(0, I₈); x_{g,j} = z_g + 0,7·ε_{g,j}, com ε ~ N(0, 1). A correlação dentro do grupo é ≈ 0,67 e entre grupos é 0.
- Score s = Σ_{g<4} w_g z_g, com w ~ N(0, 1) sorteado pela seed; os grupos 4–7 não são informativos.
- Classes ordinais por quantis de s, com proporções (r, 1) / (r + 1) para K = 2 e (r, 1, 1) / (r + 2) para K = 3. A classe maioritária
  corresponde aos valores baixos de s.
- 3 % dos rótulos trocados ao acaso (seed). As linhas são baralhadas pela seed.
- Ontologia programática = os 8 grupos verdadeiros (`GroupSemanticProvider`). É fixada antes de correr e não usa rótulos nem o teste.

**Verificação de manipulação.** Se menos de 80 % das 40 execuções sintéticas forem elegíveis (z ≥ 2), o controlo positivo considera-se
inválido e reporta-se assim, sem afinar o gerador.

## 3. Braços e variantes (fixos)
Braços ajustados no treino completo e avaliados no teste:

| Braço | Descrição |
|---|---|
| `mlp_original` | MLP (Oracle O2) |
| `c45` | C4.5 canónico |
| `trepan_original` | TO |
| `o_soft_ll` | F, o «Original equivalente» atual |
| `cand` | R_SOFT + CM + LL, **ajustado e avaliado sempre** (contrafactual, só registo; nunca define a saída) |
| `cand_perm` | o mesmo, com a ontologia permutada (fonte F, controlo) |
| `cand_rand` | o mesmo, com grupos aleatórios (`random_groups`, controlo) |
| `as_trepan` | AS-TREPAN v3.4.3 congelado = variante G0 |

**Variantes da porta.**
- Todas usam as **mesmas** dobras (`gate_folds`, K = 5) e os mesmos ajustes do candidato e de F por dobra.
- Só muda a medida, a referência ou o recuo.
- A saída de cada variante é uma função determinística: `cand` se aceitar, senão o recuo. Não há execuções extra no teste.

| Variante | Δfid medido em | Referência e recuo |
|---|---|---|
| **G0** (D1 congelada) | `S_k` | F |
| **G1** | linhas reais de validação (previsões do oráculo em `X_val`) | F |
| **G2** | linhas reais de validação | TO (ajustado nas mesmas dobras). Quando rejeita, saída ≡ TO |

Comum às três: elegibilidade P3 (z ≥ 2) e decisão `lcb_decision` (LCB(Δacc + Δfid) > 0, aritmética exata).

**Calibração aninhada.** Usa só o treino; o teste nunca entra:
- Em cada execução, o treino divide-se em T₁ (75 %, estratificado, seed derivada da master seed) e H (25 %).
- Em T₁: elegibilidade, as três variantes da porta, e `cand`, F e TO ajustados em T₁.
- Em H: o ganho **realizado** Δ_H = m(`cand`) − m(referência), com m ∈ {acc, fid}.
  - acc é medida com os rótulos reais;
  - fid é medida contra o mesmo FrozenOracle. O oráculo viu as linhas de H no treino: esta limitação fica registada.
- O teste só serve para o relatório descritivo final (estados da hierarquia), **nunca** para escolher a variante.

## 4. Quantidades, hipóteses e consequências (fixas)
**Estatística.** Por execução, depois média por unidade (dataset ou configuração) sobre as seeds. IC 95 % bootstrap percentil sobre unidades
(10 000 reamostragens, semente 0) e contagem de sinais. Estratos obrigatórios: **real** (4 unidades) e **sintético estruturado**, com r1:1 e
r4:1 em separado (4 unidades cada). Accuracy e fidelidade sempre separadas.

**Quantidades:**
- **Viés da estimativa**: b_v,m = Δ̂_v,m (média das dobras em T₁) − Δ_H,m, para v ∈ {G0, G1, G2} e m ∈ {acc, fid}.
- **Correlação de Spearman** entre Δ̂_v e Δ_H, por execução elegível, em cada estrato.
- **Discriminação**: média de Δ_H (acc + fid) nas execuções aceites menos a média nas rejeitadas, por variante.
- **Atribuição** em H e no teste: D_perm = `cand` − `cand_perm`, D_rand = `cand` − `cand_rand`, D_F = `cand` − F.
- **Estados** de `evaluate_global` no teste, com R = a saída de G0, G1 e G2, sobre **todas** as execuções.

| Hipótese | Suportada num estrato quando |
|---|---|
| **P1** — `S_k` sobrestima a fidelidade | o limite inferior do IC de b_G0,fid é > 0, **e** \|média de b_G1,fid\| < \|média de b_G0,fid\| |
| **P2** — a porta discrimina | a discriminação da variante é > 0 (média) e a correlação de Spearman é > 0 |
| **P3** — o mecanismo ontológico funciona (controlo positivo) | no sintético estruturado, o limite inferior do IC em H de D_perm **e** de D_rand é > 0, em acc **e** em fid |
| **P4** — a ontologia real acrescenta valor | o mesmo critério da P3 no estrato real (4 unidades: leitura descritiva, sem poder) |

**Consequência pré-registada** (define só o tema da emenda seguinte; o desenho concreto será outro pré-registo):

| Resultado | Emenda seguinte |
|---|---|
| P1 suportada e G1 discrimina melhor do que G0 (P2) | v3.4.4: Δfid da porta medido em linhas reais de validação |
| P3 não suportada | o problema está no mecanismo (λ, CM), não na porta: pré-registo sobre o mecanismo antes de qualquer mudança na porta |
| P3 suportada e P4 não | o mecanismo funciona quando a estrutura existe; as ontologias DEV não a trazem. Avançar para a UCI com a porta corrigida |
| Nenhuma, ou o controlo positivo inválido | não se altera a porta; reporta-se |

A escolha da referência e do recuo (G2 contra G0/G1) não se decide pelos resultados: é a decisão **D-b**, a tomar antes de correr.

## 5. Decisões para o utilizador (antes de correr)
- **D-a — Calibração aninhada (T₁/H).** Mantém o teste fora de qualquer escolha. Custo estimado ≈ 2× por execução face à campanha multi-seed
  (porta e ajustes repetidos em T₁, mais `cand_perm` e `cand_rand`). Recomendo: **sim**.
- **D-b — Referência e recuo.**
  - Manter F (`O_soft+LL`), como na v3.2/v3.4, **ou** passar a TO (G2).
  - Com G2, sempre que a ontologia não mostra ganho, a saída é exatamente o Original, o que é o contrato EQ literal (§2b).
  - Com F, a saída sem ganho carrega η₀ e LL, que não são ontológicos.
  - Recomendo: **G2 como alvo da emenda**. As três variantes registam-se na mesma, para comparação.
- **D-c — Parâmetros do gerador** (σ = 0,7; 4 de 8 grupos informativos; 3 % de ruído). Ficam fixos se aprovados.

## 6. Execução
- **Executor:** `validation/benchmark/eval_porta_d1.py`.
- **Brutos:** `raw_store.write_unit` (só de leitura, `UNIT_SHA256.json`), retoma por unidade, commit automático por unidade num ramo próprio
  (`results/porta-d1`). Um processo novo por unidade, no máximo 1 digits de cada vez, ambiente numérico de `validation.benchmark.run`.
- **Custo estimado:** ≈ 5–7 h com 4 processos. Paro e reporto se passar 2× a estimativa.
- **Relatório:** gerado só a partir dos brutos (`eval_porta_d1 report`), com todas as quantidades da §4 por estrato.

## 7. O que fica proibido
- Mudar unidades, seeds, braços, variantes, K, α, métricas ou critérios depois de começar.
- Afinar o gerador sintético depois de ver resultados.
- Repetir execuções para mudar resultados.
- Excluir unidades.
- Usar o teste para escolher a variante da porta.
- Alterar baselines, Oracles, o AS-TREPAN congelado ou qualquer ficheiro de `core/`/`gui/` nesta fase.
- Apresentar resultados DEV como confirmatórios.
