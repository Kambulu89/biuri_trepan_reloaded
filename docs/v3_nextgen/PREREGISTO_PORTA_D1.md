# Pré-registo — Porta D1 corrigida, bases η₀ ∈ {0; 0,5} e atribuição ontológica (diagnóstico DEV)

Estado: **PROPOSTA v2 para revisão. Não aprovada, nada implementado nem executado.** Substitui a proposta v1 (commit 4d696f9), que fica no
histórico. Segue o foco definido pelo utilizador em 2026-12-20.

Âmbito:
- Tudo é DEV (`observed_only`). As unidades reais já foram vistas e nada aqui é confirmatório.
- **As unidades UCI preparadas pelo utilizador ficam fora deste ciclo:** não são carregadas, listadas nem inspecionadas, e nenhum
  parâmetro se escolhe a olhar para elas. Servem só para o pré-registo confirmatório seguinte.
- Nada em `core/` nem `gui/` muda nesta fase. As variantes calculam-se num executor em `validation/benchmark/`, que reutiliza as funções
  congeladas. O AS-TREPAN v3.4.3 e os baselines ficam intactos.

## 0. O que já foi visto (multi-seed η₀ × LL, Oracle O2, `results/multiseed_osoft/` @ 8c74723)
**1. A porta D1 mede a fidelidade fora da variedade dos dados.**
- Δfid é medido em `S_k`, sorteado do `FeatureDistributionModel` **marginal** (features independentes).
- Fidelidade em `S_k` contra fidelidade no teste: bc ≈ 74 / 94 %, wine ≈ 65 / 92 %, digits ≈ 33 / 84 %.
- Nas 5 aceitações, a porta estimou em média +1,3 pp (acc) e +6,5 pp (fid); no teste realizou +0,3 e −0,3 pp face ao recuo.
- A árvore aceite cresce (bc s2024: 57 nós contra 39 do TO).

**2. A referência é `O_soft(1)+LL`, não o Original.**
- Quando rejeita, a saída carrega η₀ = 1 e LL, que não são ontológicos (tensão com o contrato EQ, §2b).
- A hierarquia mede-se contra o TO.

**3. η₀ = 0,5 contra η₀ = 1** (médias, acc / fid):
- `O_soft(0,5)` > `O_soft(1)` no wine (95,6 / 94,7 contra 94,2 / 93,3), no iris (94,7 / 95,8 contra 93,7 / 94,7) e em r4:1
  (D_S +0,75 / +1,03 contra +0,25 / −0,00).
- Não no breast_cancer (93,6 / 93,1 contra 93,6 / 93,4) nem no digits (84,0 / 84,2 contra 84,3 / 84,6).
- É uma observação DEV que motiva a inclusão de η₀ = 0,5, não evidência a seu favor.

**4. LL.** D_LL(1) no real: accuracy −0,50 [−0,80; −0,14], fidelidade neutra. Em r1:1, fidelidade +1,73 [+0,70; +3,20].

**5. Sintético anterior.** Os blocos arbitrários deram 49 de 60 execuções não elegíveis. Funciona como controlo negativo e falta um
controlo positivo.

**6. Contrafactual em falta.** O candidato não fica registado quando a porta rejeita.

## 1. Desenho: duas trilhas separadas (CLAUDE.md §2 e §2b)
**Trilha R — Reloaded ontológico (Nível 1).**
- Para cada base e ∈ {TO (η₀ = 0), O05 (η₀ = 0,5)}, o candidato é R(e) = e + mecanismos ontológicos congelados (λ `depth_decay` + m-of-n
  conceptual com polaridade). **Sem LL.**
- A porta compara R(e) com e. Se rejeitar, a saída é e.
- Com e = TO, a saída sem ganho é ≡ Original (contrato EQ literal).
- Controlos: R(e) com OWL permutada e R(e) com grupos aleatórios.
- Atribuir o ganho à ontologia exige ganho conjunto sobre e **e** sobre os dois controlos.

**Trilha AS — AS-TREPAN, sistema com mecanismos não ontológicos (Nível 2).**
- Menu: {TO, O05, O05+LL, R(TO), R(O05)}.
- O LL entra só como **candidato** (`O05+LL`), nunca imposto. A regra E5 mantém-se.
- Seleção por CV interna contra o TO. Um candidato é aceite se:
  - o LCB de (Δacc + Δfid) > 0, com t de Bonferroni para os 4 candidatos não-TO;
  - **e** a média de Δacc ≥ 0;
  - **e** a média de Δfid ≥ 0.
- Entre os aceites, ganha o de maior LCB. Se nenhum for aceite, a saída é o **TO**.
- Controlo não ontológico `o_sel`: o mesmo procedimento com o menu {TO, O05, O05+LL}.
- O AS só se atribui à ontologia pela diferença AS − `o_sel`.

**Continuidade.** O `as_trepan` v3.4.3 congelado (porta D1, recuo `O_soft(1)+LL`) corre como G0, para comparação.

**Registo contrafactual.** Todos os candidatos e controlos são ajustados no treino completo e avaliados no teste em todas as execuções. Só
ficam registados: a saída de cada trilha é a função determinística da decisão.

## 2. Medida da fidelidade na porta (as mesmas dobras K = 5, `gate_folds`)
| Medida | Onde se mede Δfid | Nota |
|---|---|---|
| **M0** | `S_k` (congelado) | referência histórica |
| **MV** | linhas reais de validação, contra as previsões do oráculo | o oráculo viu essas linhas no treino: limitação registada |
| **ML** | perturbações locais das linhas de validação: 5 por linha, x + N(0, (0,2·sd_j)²), com sd_j das linhas de ajuste da dobra | perto da variedade e fora do treino do oráculo; features discretas ou binárias não se perturbam |

Δacc mede-se sempre nas linhas reais de validação. Cada trilha regista a decisão com M0, MV e ML.

## 3. Calibração sem teste (aninhada)
- Em cada execução, o treino divide-se em T₁ (75 %, estratificado, seed derivada) e H (25 %).
- Em T₁ correm as portas de ambas as trilhas, com as três medidas, e os ajustes de todos os candidatos.
- Em H mede-se o ganho **realizado**.
- A escolha da medida e da regra para a emenda seguinte usa **só H**.
- O teste entra apenas no relatório descritivo: estados de `evaluate_global` e nós da árvore.

## 4. Unidades (fixas)
**Reais (DEV).** iris, wine, breast_cancer, digits × seeds 42, 7, 123, 2024, 11 = 20 execuções. OWL do registo, Oracle O2, holdout de 25 %,
`as_trepan_config`.

**Sintético estruturado (controlo positivo).** n ∈ {400, 1200} × r ∈ {1, 4} × K ∈ {2, 3} × seeds 201–205 = 40 execuções.
- 8 grupos × 5 features; x_{g,j} = z_g + 0,7·ε; z, ε ~ N(0, 1).
- Score s = Σ_{g<4} w_g z_g, com w ~ N(0, 1).
- Classes ordinais por quantis de s, com proporções (r, 1) ou (r, 1, 1).
- 3 % de rótulos trocados.
- Ontologia = os grupos verdadeiros (`GroupSemanticProvider`).
- **Verificação de manipulação:** se menos de 80 % das execuções forem elegíveis (z ≥ 2), o controlo é inválido e reporta-se assim, sem
  afinar.

## 5. Quantidades, hipóteses e consequências (fixas)
**Estatística.** Média por unidade sobre as seeds. IC 95 % bootstrap percentil sobre unidades (10 000, semente 0) e sinais. Estratos: real;
sintético r1:1; sintético r4:1. Accuracy e fidelidade sempre separadas. O número de nós reporta-se ao lado.

| Hipótese | Suportada num estrato quando |
|---|---|
| **P1** — M0 sobrestima a fidelidade | o limite inferior do IC do viés (Δ̂fid_M0 − Δfid_H) é > 0, e o \|viés\| de MV ou ML é menor |
| **P2** — a porta discrimina | por medida: Δ_H médio (acc + fid) das aceites > o das rejeitadas, e Spearman(Δ̂, Δ_H) > 0 |
| **P3** — o mecanismo funciona (controlo positivo) | no sintético estruturado, em H: R(TO) − TO, R(TO) − perm e R(TO) − rand com limite inferior do IC > 0, em acc **e** fid |
| **P4** — a ontologia real acrescenta | o mesmo critério da P3 no real (4 unidades: descritivo) |
| **P5** — a ontologia acrescenta ao sistema | AS − `o_sel` em H, com limite inferior do IC > 0 em acc e fid |

**Regra fixada para escolher a medida da emenda (só com H):**
- Escolhe-se a medida com menor \|viés\| médio de fidelidade sobre os três estratos, entre as que têm discriminação > 0 em todos.
- Em empate, ganha MV.
- Se nenhuma discriminar, a porta não se altera.

| Resultado | Emenda seguinte |
|---|---|
| P1 suportada e uma medida passa a regra | v3.5: porta com essa medida; trilha R com recuo para a base; AS com recuo TO |
| P3 não suportada | o problema está no mecanismo, não na porta: pré-registo sobre o mecanismo; a porta não muda |
| P3 suportada, P4 não | o mecanismo funciona quando a estrutura existe; avançar para a UCI com a porta corrigida |
| P5 não suportada, mas a AS supera o TO | o ganho do sistema é não ontológico (η₀, LL) e reporta-se assim, sem o atribuir à ontologia |

## 6. Execução e custo
- **Executor:** `validation/benchmark/eval_porta_d1.py`, com smoke prévio em iris s42 (inclui confirmar que R(TO) corre e que a saída da
  trilha R com rejeição ≡ TO).
- **Brutos:** `raw_store.write_unit` com `UNIT_SHA256.json`, retoma, commit automático por unidade no ramo `results/porta-d1`, ambiente
  numérico de `validation.benchmark.run`, um processo por unidade, no máximo 1 digits.
- **Custo estimado:** ≈ 4× por execução face à multi-seed (5 candidatos × 5 dobras, em T₁ e no treino completo), ≈ 12–16 h com 4 processos.
  Paro e reporto se passar 2×.

## 7. Decisões para o utilizador (antes de implementar)
- **D-a.** Calibração aninhada T₁/H. Recomendo: sim.
- **D-b.** Trilha R com recuo para a base, e AS com recuo TO. Recomendo: sim.
- **D-c.** h = 0,2 na medida ML. Recomendo: sim.
- **D-d.** Bonferroni sobre os 4 candidatos não-TO na AS. Recomendo: sim.
- **D-e.** Gerador do controlo positivo como na §4. Recomendo: sim.

## 8. Proibido
- Mudar unidades, seeds, braços, menus, medidas, K, α, métricas ou critérios depois de começar.
- Afinar o gerador.
- Repetir execuções.
- Excluir unidades.
- Usar o teste para escolher medida, menu ou regra.
- Tocar nas unidades UCI.
- Alterar baselines, Oracles, o AS-TREPAN congelado, `core/` ou `gui/` nesta fase.
- Apresentar DEV como confirmatório.
