# Pré-registo — Porta D1 corrigida, bases η₀ ∈ {0; 0,5} e atribuição ontológica (diagnóstico DEV)

Estado: **APROVADO pelo utilizador em 2026-12-20** (v2, commit b5b8d77), com D-a, D-b, D-c e D-e tal como estavam e com três ajustes
fixados neste commit **antes de qualquer implementação ou execução**:
- D-d passa a Holm-Bonferroni com α ∈ {0,05; 0,10}, escolhido em H (§1, §5);
- garantia explícita de não-fuga na ML (§2);
- execução faseada (§6).

Substitui a proposta v1 (commit 4d696f9), que fica no histórico.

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
- Seleção por CV interna contra o TO, com **Holm-Bonferroni** sobre os m = 4 candidatos não-TO:
  - para cada candidato c, sobre Δ_k = (acc + fid)_c − (acc + fid)_TO nas K = 5 dobras: média, variância amostral e
    t_c = média / (sd/√K); com variância 0 e média > 0, t_c = +∞;
  - ordenam-se os candidatos por t_c decrescente (empate: a ordem do menu);
  - o i-ésimo (i = 1…4) passa se média > 0 **e** média² > c_i²·var/K (aritmética exata, como `lcb_decision`), com
    c_i = t(1 − α/(m − i + 1); 4);
  - o procedimento para no primeiro que falha.
- Valores críticos fixos (unilaterais, g.l. = 4; tabela própria, independente da versão do scipy):

  | α | c₁ (α/4) | c₂ (α/3) | c₃ (α/2) | c₄ (α) |
  |---|---|---|---|---|
  | 0,05 | 3,495 | 3,186 | 2,776 | 2,132 |
  | 0,10 | 2,776 | 2,501 | 2,132 | 1,533 |

  - No candidato mais forte (c₁), o Holm coincide com o Bonferroni: só alivia o 2.º e seguintes.
  - O alívio real na decisão está em α = 0,10, com c₁ = 2,776 em vez de 3,495 (a porta D1 atual, com um único teste, usa 2,132).
- Aceite = passa o Holm **e** média de Δacc ≥ 0 **e** média de Δfid ≥ 0.
- Entre os aceites, ganha o de maior t_c. Se nenhum for aceite, a saída é o **TO**.
- Registam-se as duas decisões, α = 0,05 e α = 0,10. O α da emenda escolhe-se pela regra da §5, só com H.
- O α = 0,10 tem precedente numa porta anterior do projeto (`docs/RELOADED_EVOLUIDO_FASES_1_2.md`, bootstrap unilateral). Não existe
  `BENCHMARK_MANIFEST_v2` no repositório: só v1.
- A trilha R (um único teste por base) mantém a regra congelada: t(0,95; 4) = 2,132.
- Controlo não ontológico `o_sel`: o mesmo procedimento com o menu {TO, O05, O05+LL}, ou seja, Holm com m = 2, c₁ = t(1 − α/2; 4) e
  c₂ = t(1 − α; 4), com os mesmos dois α.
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

**ML — não-fuga (fixado):**
- **Origem dos pontos.** Os pontos perturbados geram-se **só** a partir das linhas `val_fold` da dobra, e sd_j calcula-se **só** nas
  linhas `train_fold` da mesma dobra.
- **Porta da calibração.** Corre dentro de T₁: dobras, `val_fold` e `train_fold` são subconjuntos de T₁. A reserva H e o teste nunca
  entram na geração, no sd_j nem no ajuste.
- **Porta da saída descritiva no teste.** Corre no treino completo. O teste continua fora, e esta porta não alimenta nenhuma escolha.
- **Teste automático.** O executor verifica que os índices usados na geração ⊂ `val_fold`, que os do sd_j ⊂ `train_fold`, e que ambos
  são disjuntos de H e do teste.
- **Semente.** `SeedSequence([seed, 0xD1, k, 0x4D4C])`.
- **Features discretas.** O critério é o próprio do `FeatureDistributionModel`, aplicado às linhas `train_fold`.
  - **Binárias** (2 valores) ficam intactas.
  - **Discretas numéricas com ≥ 3 valores** são perturbadas como contínuas e arredondadas ao valor mais próximo observado em
    `train_fold`. Sem isto, no digits (píxeis inteiros 0–16, todos discretos por esse critério) a ML seria igual à MV.
  - Limitação registada: uma feature categórica codificada com ≥ 3 inteiros seria tratada como ordinal.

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

**Regra fixada para escolher o α da AS (só com H, depois de fixada a medida):**
- Para cada α ∈ {0,05; 0,10}, calcula-se o ganho realizado em H da saída da AS contra o TO, separadamente em acc e em fid, por estrato.
- Escolhe-se α = 0,10 só se:
  - a média sobre os três estratos de (Δacc_H + Δfid_H) for maior do que com α = 0,05;
  - **e**, com α = 0,10, as médias de Δacc_H e de Δfid_H forem ≥ 0 em todos os estratos.
- Caso contrário, fica α = 0,05.
- Registam-se sempre as taxas de aceitação com os dois α.
- Se nenhuma discriminar, a porta não se altera.

| Resultado | Emenda seguinte |
|---|---|
| P1 suportada e uma medida passa a regra | v3.5: porta com essa medida; trilha R com recuo para a base; AS com recuo TO |
| P3 não suportada | o problema está no mecanismo, não na porta: pré-registo sobre o mecanismo; a porta não muda |
| P3 suportada, P4 não | o mecanismo funciona quando a estrutura existe; avançar para a UCI com a porta corrigida |
| P5 não suportada, mas a AS supera o TO | o ganho do sistema é não ontológico (η₀, LL) e reporta-se assim, sem o atribuir à ontologia |

## 6. Execução e custo
- **Executor:** `validation/benchmark/eval_porta_d1.py`.
- **Ordem fixada:**
  1. **Merges** dos PRs #65 e #66 com a CI toda verde.
  2. **Testes rápidos**, que contam como unidades da campanha se nada mudar no executor; se mudar, repetem-se e as primeiras ficam
     arquivadas como smoke. São três:
     - iris s42: R(η₀ = 0) corre, a saída da trilha R com rejeição ≡ TO, e o teste automático de não-fuga passa;
     - 1 unidade sintética estruturada (n1200_r1_k2 s201): elegibilidade e funcionamento das três medidas;
     - digits s42: tempo e memória reais, para reestimar o custo.
  3. **Campanha completa:**
     - `ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1)` desde o arranque, no máximo 1 digits em simultâneo;
     - `raw_store.write_unit` com `UNIT_SHA256.json` e retoma;
     - commit e push automáticos por unidade concluída no ramo `results/porta-d1`;
     - ambiente numérico de `validation.benchmark.run`.
- **Custo estimado:** ≈ 4× por execução face à multi-seed (5 candidatos × 5 dobras, em T₁ e no treino completo), ≈ 12–16 h com 4 processos.
  Paro e reporto se passar 2×.

## 7. Decisões (fechadas em 2026-12-20)
- **D-a.** Calibração aninhada T₁/H. **Aprovada.**
- **D-b.** Trilha R com recuo para a base, e AS com recuo TO. **Aprovada.**
- **D-c.** h = 0,2 na medida ML. **Aprovada**, com a regra de não-fuga e de features discretas da §2.
- **D-d.** **Ajustada pelo utilizador:** Holm-Bonferroni na AS (m = 4; m = 2 no `o_sel`), α ∈ {0,05; 0,10} registados, α da emenda
  escolhido em H pela regra da §5.
- **D-e.** Gerador do controlo positivo como na §4. **Aprovada.**

## 8. Proibido
- Mudar unidades, seeds, braços, menus, medidas, K, α, métricas ou critérios depois de começar.
- Afinar o gerador.
- Repetir execuções.
- Excluir unidades.
- Usar o teste para escolher medida, menu ou regra.
- Tocar nas unidades UCI.
- Alterar baselines, Oracles, o AS-TREPAN congelado, `core/` ou `gui/` nesta fase.
- Apresentar DEV como confirmatório.

## 9. Esclarecimentos de implementação (fixados antes de qualquer execução)
Pontos que o texto acima deixava em aberto, decididos ao escrever o executor e o relatório (`eval_porta_d1.py`, `report_porta_d1.py`),
**antes** dos testes rápidos:
1. **Candidatos R não elegíveis.** Quando z < 2, R(TO) e R(O05) não se ajustam nas dobras da porta e contam como não aceites. Na AS, m
   continua a ser 4 (o mais conservador). Na trilha R, a saída é a base.
2. **Ajustes em H.** Em T₁/H, R(·) e os quatro controlos ajustam-se **sempre**, independentemente da elegibilidade, porque a P3 mede o
   mecanismo e não a porta.
3. **Decisões calculadas no relatório.** O executor regista só contagens exatas (acertos por dobra, por candidato e por medida; acertos
   em H). As decisões calculam-se no relatório com aritmética de frações.
4. **Pares do viés (P1).** Todos os pares avaliados na porta aninhada:
   - trilha R: R(TO) − TO e R(O05) − O05;
   - AS: cada um dos 4 candidatos − TO.

   Média por execução, depois por unidade. A regra da medida usa o conjunto «todos»; R e AS também se reportam em separado.
5. **Discriminação (P2).** Usa as decisões da trilha R (um teste por base), agregando os pares do estrato entre execuções:
   - média de Δ_H (acc + fid) das aceites menos a das rejeitadas;
   - a Spearman usa todos os pares do estrato;
   - se um estrato não tiver aceites ou não tiver rejeitadas, a discriminação fica indefinida e essa medida falha a condição «> 0 em
     todos os estratos».
6. **Regra do α.** «Média sobre os três estratos de (Δacc_H + Δfid_H)» = média, sobre os estratos, da soma das médias por unidade de Δacc_H
   e de Δfid_H.
7. **Linha do braço `porta_d1`.** O braço `porta_d1` é só o registo das portas: a sua linha de métricas é a do TO reajustado, e fica fora
   de todas as análises.

## 10. Emenda pré-campanha — oráculo aninhado em T₁ (aprovada pelo utilizador em 2026-12-20, antes da campanha)
**Motivo.** Encontrado no teste rápido do iris s42 (diretório de depuração; não conta como unidade da campanha):
- em H, a fidelidade realizada era **exatamente** a accuracy em todos os braços;
- na MV acontecia o mesmo;
- causa: o FrozenOracle foi treinado com essas linhas e reproduz-lhes os rótulos.

Sem esta emenda, a P1 de fidelidade no estrato real mediria accuracy.

**Alteração:**
- **O oráculo aninhado.** Em cada execução treina-se um segundo MLP **só em T₁**, com a mesma receita (Oracle O2, `optimized_acc`) e a
  mesma seed, e congela-se (`freeze_oracle`, builder `porta_d1_nested_t1`).
- **O que o usa.** Serve **apenas** a porta aninhada (rótulos de `S_k`, MV e ML; professor das árvores nas dobras de T₁) e os ajustes
  T₁ → H. A fidelidade realizada em H mede-se contra ele, em linhas que nunca viu, como no teste.
- **O que não muda.** Todas as saídas, a porta no treino completo, as métricas de teste e a fidelidade reportada continuam a usar o
  FrozenOracle intacto (contrato do oráculo inalterado).
- **Registo.** Ficam registados os dois `oracle_id` e a accuracy do oráculo aninhado em H.

**Limitação registada.** O orçamento estrutural (o tuning ontology-blind, CV 5×3) vem do treino completo, como em todos os braços, e não
se repete em T₁ (custo). Os hiperparâmetros estruturais viram as linhas de H. Esses hiperparâmetros não dependem da ontologia nem do
candidato.

**Testes rápidos.** O iris s42 e o sintético s201 repetem-se com esta versão. As corridas de depuração anteriores ficam arquivadas como
smoke e não contam.
