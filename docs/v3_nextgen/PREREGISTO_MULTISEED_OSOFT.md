# Pré-registo — Multi-seed η₀ ∈ {0; 0,5; 1} × LL, e proposta AS-TREPAN com seleção interna e porta contra o Original

Estado:
- **Parte A (campanha multi-seed, §1, §2 e §4): APROVADA pelo utilizador em 2026-12-20**, com dois ajustes: braço `O_soft(0,5)`; leitura de
  `D_S` estratificada por r1:1 / r4:1 / r9:1. Este commit fixa o desenho **antes** de qualquer execução da campanha.
- **Parte B (proposta `as_sel`, §3): NÃO aprovada e NÃO corre nesta campanha.** Fica como proposta para revisão separada.
  Se for aprovada, corre noutra campanha, com os mesmos critérios B1 e B2.

Tudo é DEV (`observed_only`) e nada aqui é confirmatório. Se a Parte B passar, a confirmação será feita noutro pré-registo, com datasets nunca vistos.

## 0. Transparência — o que já foi visto (e motivou este documento)
Evidência arquivada em `results/diag_osoft_o2/` (ramo `docs/preregisto-multiseed-osoft`):
- `synth.jsonl` (sha256 b10ac322…) e `real.jsonl` (90ae3485…);
- os scripts `diag_osoft.py` e `wine_ll_cf.py`;
- a saída `wine_ll_cf_output.txt`.

**1. Sintéticos com O2, seed 101** (9 configurações com TO > C4.5).
- Δfid(`O_soft+LL` − TO) = −2,0 pp, decomposto em −1,6 pp do `O_soft` (η₀ = 1) e −0,4 pp das LL.
- A E5 desligou as LL em todos os r4:1 e r9:1.

**2. Efeito de seleção** (60 execuções O1/O2 secundárias), Δ = `O_soft+LL` − TO:

| Subconjunto | Unidades | Δacc | Δfid |
|---|---|---|---|
| TO > C4.5 | 32 | −0,9 pp | −0,8 pp |
| TO ≤ C4.5 | 28 | +1,3 pp | +2,7 pp |
| total | 60 | +0,1 pp | +0,8 pp |

**3. Reais com O2, seeds 42 e 7.**
- wine, breast_cancer e digits foram sempre elegíveis (z ≥ 3,4).
- A porta D1 rejeitou o AS-TREPAN em 5 de 6 unidades.
- digits s7: `O_soft` 86,9 contra TO 83,8 em accuracy.

**4. Campanha v3.4.2 com o Oracle factory** (`docs/evidence/v342_ablacao`, 5 master seeds). Média sobre seeds, em pp:

| Dataset | `O_soft` − TO (acc / fid) | LL − `O_soft` (acc / fid) |
|---|---|---|
| iris | +1,05 / −1,05 | −0,53 / −1,58 |
| wine | +1,78 / +1,33 | +0,89 / +0,89 |
| breast_cancer | +0,28 / +0,56 | −0,14 / −0,14 |
| digits | +1,56 / +1,33 | −0,09 / −0,09 |

- No wine, a seed 42 é a pior: −4,4 / −4,4.
- Nas 3 seeds do wine com TO > C4.5, a média de `O_soft` − TO é −2,2 / −0,7.

**5. wine s42 com o Oracle factory_balanced** (igual ao factory, porque r_train < 3), contrafactual sobre a **mesma** árvore `O_soft`:

| Variante | acc | fid | Folhas lineares |
|---|---|---|---|
| v3.4.3 | 93,3 | 88,9 | 1 (35 bloqueadas por suporte) |
| sem a regra de suporte E2 da v3.4.1 (≥ max(30, 10·K) linhas reais) | 95,6 | 91,1 | 15 (13 nós podados) |
| TO | 97,8 | 93,3 | — |

- A regra que reduz as folhas lineares é a **E2 da v3.4.1** (suporte real mínimo), não a E4.
- Mesmo sem ela, o `O_soft+LL` fica abaixo do TO.

**Já vistas:**
- sintéticos: seed 101;
- reais com O2: seeds 42 e 7;
- reais com factory: todas as seeds da campanha v3.4.2.

Todas as análises reportam-se também **sem** as unidades já vistas com O2.

## 1. Unidades, Oracle e execução (fixo — Parte A aprovada)
- **Oracle:** O2 (`optimized_acc`), o mesmo MLP congelado consultado por todos os braços.
- **Execução:** a do modo AS-TREPAN (`as_trepan_config`: holdout 25 % estratificado, tuning estrutural congelado). Partição e geração usam a seed.
- **Ambiente numérico:** o das campanhas (`validation.benchmark.run`: BLAS com 1 thread, sem AVX-512).
- **Executor:** `validation/benchmark/eval_multiseed_osoft.py`. Nada em `core/` é alterado. O braço η₀ = 0,5 é o braço `o_soft` do núcleo com
  outro valor de `hybrid_gain_eta0`.
- **Brutos:** `raw_store.write_unit` (só de leitura, `UNIT_SHA256.json`), retoma por unidade e commit automático de cada unidade concluída no
  ramo de resultados `results/multiseed-osoft`.

**Unidades (80 execuções):**

| Bloco | Unidades | Seeds | Execuções |
|---|---|---|---|
| Sintético | as **12** configurações de `eval_oracles_o1o2` (n {400, 1200} × razão {1, 4, 9} × K {2, 3}; ontologia programática de 8 grupos de 5 features) | 101–105 | 60 |
| Real DEV | iris, wine, breast_cancer, digits (OWL do registo) | master seeds 42, 7, 123, 2024, 11 | 20 |

- Inferência por unidade (configuração ou dataset); as seeds são réplicas.
- **Nenhuma execução é filtrada por TO > C4.5.**
- Custo estimado: 4–6 h com 4 processos. **Se passar o dobro, paro e reporto**; nunca troco a configuração científica.
- Execuções já vistas: sintéticos seed 101; wine, breast_cancer e digits com seeds 42 e 7 (com O2).

## 2. Braços (Parte A)

| Braço | Definição |
|---|---|
| `mlp_original`, `c45`, `trepan_original` | baselines congelados; o TO é exatamente η₀ = 0 (`_soft_context` devolve `None`) |
| `o_soft05`, `o_soft05_ll` | Original + ganho híbrido **η₀ = 0,5** (n₀ = S_min), sem e com LL (`LL_KW` atual, E2 e E5 incluídas) |
| `o_soft`, `o_soft_ll` | η₀ = 1,0 (v3.4.3), sem e com LL |
| `as_trepan` | AS-TREPAN v3.4.3 atual (porta D1 contra `o_soft_ll`) |

## 3. Parte B — `as_sel`: seleção interna com porta contra o Original (PROPOSTA; não aprovada, não corre nesta campanha)
Usa só o treino; o teste nunca entra.

1. **Candidatos.** `c = (η₀, LL, ontologia)` com η₀ ∈ {0, 1}, LL ∈ {não, sim} e ontologia ∈ {não, sim}. A referência é
   `c₀ = (0, não, não)`, exatamente o Trepan-Original.
   - Os candidatos com ontologia usam `R_SOFT + CM` com o η₀ do candidato. Só entram se a ontologia for efetiva **e** P3 der z ≥ 2.
   - Caso contrário, `as_sel` ≡ `o_sel` (estados S0–S2 do contrato EQ).
   - `m` = número de candidatos ≠ `c₀`: 7 com ontologia, 3 sem.
2. **Dobras.** As mesmas K = 5 dobras estratificadas da porta D1 (`gate_folds`, semente da unidade), iguais para todos os candidatos. Cada dobra:
   - ajusta todos os candidatos na parte de ajuste; as LL são um invólucro pós-ajuste da mesma árvore e não exigem nova árvore;
   - mede `Δacc_c,k` nas linhas reais de validação;
   - mede `Δfid_c,k` na amostra `S_k` do Oracle sorteada só da dobra de ajuste (`fidelity_sample`, como em D1), sempre contra `c₀`.
3. **Porta D2** (nova; a D1 existente não muda). Um candidato `c` é aceite sse:
   - `média(Δacc + Δfid) − t(1 − 0,05/m; K − 1)·EP > 0`, ou seja, a LCB de D1 com correção de Bonferroni pelos m candidatos;
   - **e** `média(Δacc) ≥ 0`;
   - **e** `média(Δfid) ≥ 0`, isto é, não pior em média em nenhuma das duas métricas.
4. **Escolha.** Entre os aceites, o de maior `média(Δacc + Δfid)`. Em empate, o mais simples: menos mecanismos ativos, pela ordem ontologia, LL, η₀.
   **Se nenhum for aceite, o resultado é exatamente o Trepan-Original (`c₀`).**
5. **Modelo final.** O candidato escolhido, reajustado a todo o treino. Todas as consultas ao Oracle ficam contabilizadas
   (`oracle_accounting_`, âmbitos `sel::…`).

**Natureza científica (CLAUDE.md §2b):**
- A seleção de η₀ e das LL **não é ontológica**. Por isso existe o `o_sel`, o mesmo procedimento sem candidatos ontológicos.
- **Nível 1** (ganho da ontologia): `as_sel` contra `o_sel`, com os mesmos dados, Oracle, dobras e orçamento.
- **Nível 2** (cadeia completa): `as_sel` contra o TO e o C4.5 congelados.
- `as_sel` **não** reivindica ganho ontológico quando escolhe um candidato sem ontologia.

**Garantia (só esta):** quando nenhum candidato passa a porta, `as_sel` ≡ TO. Previsões, fidelidade e accuracy são idênticas. Não há garantia de
que um candidato aceite não perca no teste; isso é o que a Parte B mede.

**Implementação (só depois de aprovado):**
- Braços novos `o_sel` e `as_sel` em `core/as_trepan.py`, fora de `GUI_ARM_IDS`. A GUI só muda num passo posterior, se a Parte B passar.
- Testes obrigatórios:
  - os braços existentes ficam idênticos byte a byte (brutos DEV seed 42);
  - sem ontologia, `as_sel` ≡ `o_sel`;
  - com todos os candidatos rejeitados, `as_sel` ≡ TO;
  - a seleção usa só o treino;
  - o verificador de agnosticismo passa.

### Critérios da Parte B (para quando for aprovada)
Definições: `D_SEL` = m(`as_sel`) − m(TO); `D_V343` = m(`as_trepan`) − m(TO); `D_ONT` = m(`as_sel`) − m(`o_sel`); m ∈ {accuracy, fidelidade}.
A estatística é a mesma da §4, incluindo os estratos r1:1, r4:1, r9:1 e real.

| Critério | Condição |
|---|---|
| **B1** — não-degradação | média de `D_SEL` ≥ 0 em accuracy **e** fidelidade em cada estrato (r1:1, r4:1, r9:1, real), e proporção de execuções com `D_SEL` < 0 em alguma métrica **menor** do que a de `D_V343` |
| **B2** — mantém ganhos | média de `D_SEL` no digits > 0 em accuracy e em fidelidade |
| **B3** — hierarquia | estados de `core/hierarchy_contract.evaluate_global` (R = `as_sel` e R = `as_trepan`) sobre **todas** as execuções; reportam-se e não são critério |

Também se reportam:
- a frequência com que cada candidato é escolhido;
- a frequência de recuo para `c₀`;
- `D_ONT` (Nível 1).

**A Parte B passa sse B1 e B2 se verificarem.** Nesse caso propõe-se um manifesto AS-TREPAN v3.5 e um pré-registo confirmatório em datasets
novos (UCI), nunca DEV. Se falhar, reporta-se e o AS-TREPAN v3.4.3 fica como está.

## 4. Quantidades e análises da Parte A (fixas)
**Quantidades** (por execução; m ∈ {accuracy, fidelidade}, sempre separadas; BA, macro-F1 e precision são complementares e ficam nos brutos):
- `D_S(η₀)` = m(`o_soft{η₀}`) − m(TO), para η₀ ∈ {0,5; 1};
- `D_LL(η₀)` = m(`…_ll`) − m(sem LL), **só** nas execuções com LL ativas (controlo: nas desligadas por E5 tem de dar 0);
- `D_SLL` = m(`o_soft_ll`) − m(TO);
- `D_AS` = m(`as_trepan`) − m(TO).

**Estatística.**
- Média por unidade sobre as seeds; depois média sobre unidades, com IC 95 % bootstrap percentil sobre unidades (10 000 reamostragens, semente 0) e contagem de sinais.
- **Leitura estratificada obrigatória** por bloco de desequilíbrio: **sintético r1:1, r4:1, r9:1** (4 unidades cada; razão de treino) e **real**
  (4 unidades). O agregado sintético aparece só **depois** dos estratos e nunca os substitui.
- Cada análise aparece com todas as execuções e sem as já vistas.
- Relatório gerado só dos brutos: `eval_multiseed_osoft report`.

**Hipóteses** (cada estrato avaliado à parte; uma perda num estrato não é compensada por ganhos noutro):

| Hipótese | Suportada num estrato quando |
|---|---|
| **A1** — o ganho híbrido η₀ = 1 degrada o TO | o limite superior do IC de `D_S(1)` é < 0 (fidelidade; e, à parte, accuracy) |
| **A2** — η₀ = 0,5 evita as perdas | a média de `D_S(0,5)` é ≥ 0 em fidelidade **e** accuracy nos estratos onde a de `D_S(1)` é < 0, **e** a média de `D_S(0,5)` no real e em r1:1 não fica abaixo de 0 |
| **A3** — as LL prejudicam | o limite superior do IC de `D_LL(η₀)` em fidelidade é < 0 |
| **A4** — efeito de seleção | `D_SLL` condicionado a TO > C4.5 (mesma execução) contra o incondicional; artefacto dominante se o IC incondicional incluir ou estiver acima de 0 e o condicional for < 0 |
| **A5** — porta D1 | taxas de não elegível, rejeitada e aceite por estrato; estados de `evaluate_global` (R = `as_trepan`) sobre **todas** as execuções |

**Consequência pré-registada** (só define o tema da emenda seguinte; o desenho concreto será outro pré-registo):

| Resultado | Emenda seguinte |
|---|---|
| A1 suportada só em r4:1/r9:1 **e** A2 suportada | η₀ dependente do regime, **ou** seleção interna de η₀ (Parte B, com `o_sel` como controlo) |
| A1 suportada e A2 não suportada | ganho híbrido desligado ou selecionado por porta contra o Original (Parte B) |
| A3 suportada | LL (regra de suporte ou uso), nos dois lados |
| Nenhuma, A4 artefacto dominante | não se mexe no `O_soft` nem nas LL; foco na potência da porta D1 e no mecanismo ontológico |

## 5. O que fica proibido
- Mudar unidades, seeds, braços, candidatos, α, K, métricas ou critérios depois de começar.
- Repetir execuções para mudar resultados.
- Excluir unidades.
- Usar o teste na seleção.
- Dar ao Reloaded um mecanismo não ontológico que não exista no `o_sel`.
- Alterar baselines, Oracles ou braços existentes.
- Apresentar resultados DEV como confirmatórios.
