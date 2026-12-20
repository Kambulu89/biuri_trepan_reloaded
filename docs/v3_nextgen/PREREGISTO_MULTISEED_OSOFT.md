# Pré-registo — Diagnóstico multi-seed: `O_soft` vs `O_soft+LL` vs Trepan-Original (Oracle O2)

Estado: **proposto em 2026-12-20, ANTES de qualquer corrida multi-seed.** Fica fixado quando o utilizador o aprovar; até lá nada corre.
Natureza: **diagnóstico DEV (`observed_only`)**. Não altera `core/`, `gui/`, baselines, tuning congelado (η₀, porta D1, P3, LL) nem Oracles.
Serve só para decidir **qual** componente (se algum) será objeto de uma emenda pré-registada posterior.

## Transparência — o que já foi visto
Brutos exploratórios em `results/diag_osoft_o2/` (script `diag_osoft.py`; sha256 `synth.jsonl` b10ac322…, `real.jsonl` 90ae3485…).
O script re-executa `core.as_trepan.run_as_trepan` com o braço `o_soft` acrescentado. As 9 unidades sintéticas reproduzem exatamente
`results/oracles_o1o2/secondary.jsonl`.

- **Sintéticos, O2, seed 101** (9 configurações com TO > C4.5):
  - Δfid(`O_soft+LL` − TO) = −2,0 pp, decomposto em −1,6 pp do `O_soft` e −0,4 pp das LL.
  - A E5 desligou as LL em todos os r4:1 e r9:1.
- **Reais, O2, seeds 42 e 7:**
  - wine, breast_cancer e digits foram sempre elegíveis (z ≥ 3,4).
  - A porta D1 rejeitou o AS-TREPAN em 5 de 6 unidades.
- **Efeito de seleção observado** (60 execuções do `secondary.jsonl`), Δ = `O_soft+LL` − TO:

  | Subconjunto | Unidades | Δacc | Δfid |
  |---|---|---|---|
  | TO > C4.5 | 32 | −0,9 pp | −0,8 pp |
  | TO ≤ C4.5 | 28 | +1,3 pp | +2,7 pp |
  | total | 60 | +0,1 pp | +0,8 pp |

  Com uma partição por unidade, filtrar por TO > C4.5 favorece partições boas para o TO.

**Consequência:**
- A hipótese «o `O_soft` perde fidelidade para o TO» **foi gerada nestes dados**. Por isso testa-se com réplicas novas e reporta-se sempre também
  **sem** as unidades já vistas.
- Já vistas: seed 101 nos sintéticos; seeds 42 e 7 em wine, breast_cancer e digits.

## Desenho (fixo)
**Execução e braços.** `run_as_trepan(dataset, ontologia, seed, oracle="optimized_acc", arms=…)`, com:
- a configuração do modo AS-TREPAN (`as_trepan_config`: holdout 25 % estratificado, tuning estrutural congelado);
- os braços `mlp_original`, `c45`, `trepan_original`, `o_soft`, `o_soft_ll`, `as_trepan`.

Script novo só em `validation/benchmark/` (`eval_multiseed_osoft.py`). Retomável, um registo jsonl por execução, com as mesmas colunas do diagnóstico
exploratório:
- accuracy, BA, macro-F1, precision macro, fidelidade, nós;
- da auditoria LL: razão prevista, `linear_disabled_by_imbalance`, folhas lineares, nós podados;
- da porta: decisão, z, LCB.

**Unidades (inferência = configuração/dataset; seeds = réplicas):**

| Bloco | Unidades | Seeds | Execuções | Ontologia |
|---|---|---|---|---|
| Sintético | as **12** configurações de `eval_oracles_o1o2`: n {400, 1200} × razão {1, 4, 9} × K {2, 3} | 101–105 (a geração dos dados e a partição usam a seed) | 60 | programática de `eval_oracles_o1o2` (8 grupos de 5 features) |
| Real DEV | iris, wine, breast_cancer, digits | master seeds 42, 7, 123, 2024, 11 | 20 | OWL do registo (`validation/benchmark/datasets.py`) |

- **Nenhuma configuração ou dataset é filtrado por TO > C4.5.** Todas as execuções entram.
- Custo estimado, a partir do exploratório: cerca de 5–7 h com 3–4 processos. O digits leva cerca de 45 min por execução.

## Quantidades (por execução; depois média por unidade sobre as seeds)
- `D_S` = m(`o_soft`) − m(`trepan_original`): o efeito do ganho híbrido η₀ = 1.
- `D_LL` = m(`o_soft_ll`) − m(`o_soft`): o efeito das folhas lineares.
  - Reportado em separado nas execuções com LL ativas (`linear_disabled_by_imbalance = False`) e nas desligadas.
  - Nas desligadas espera-se 0 por construção; um valor ≠ 0 é um defeito a investigar.
- `D_AS` = m(`as_trepan`) − m(`o_soft_ll`), em geral e só nas execuções aceites pela porta.
- m ∈ {accuracy, fidelidade}. Ambas são sempre reportadas, separadas.
- BA, macro-F1 e precision são complementares.

## Análises e regras de decisão (fixas)
**Estatística.** Média sobre unidades, com IC 95 % bootstrap percentil sobre unidades (10 000 reamostragens, semente 0) e contagem de sinais.
- Sintético (12 unidades) e real (4 unidades) reportam-se em separado.
- Cada análise reporta-se com **todas** as seeds e **sem** as unidades já vistas (seed 101 sintética; 42 e 7 reais).

**H1 — o `O_soft` perde estruturalmente para o TO.**
- Suportada se, no bloco sintético, o limite superior do IC de `D_S(fid)` for < 0 **e** a média real de `D_S(fid)` for < 0.
- O mesmo critério aplica-se em separado à accuracy.
- Também se reporta `D_S` por razão (1, 4, 9).

**H2 — as LL prejudicam.** Suportada se o limite superior do IC de `D_LL(fid)` for < 0, calculado nas execuções com LL ativas e agregado por
unidade (só unidades com ≥ 1 execução ativa).

**H3 — efeito de seleção.**
- Calcula-se `Δ(O_soft+LL − TO)` nas execuções com TO > C4.5 (accuracy da mesma execução) e em todas.
- **Artefacto dominante** se a média incondicional tiver IC que inclui ou está acima de 0 enquanto a condicional é < 0.

**H4 — porta D1.** Taxas de elegibilidade (z ≥ 2) e de aceitação entre as elegíveis. Nas aceites, `D_AS` e `as_trepan − trepan_original`.

**Hierarquia.** Estado de `core/hierarchy_contract.evaluate_global` por execução, com AS-TREPAN como R. Contagens sobre **todas** as execuções.

**Consequência pré-registada** (só define o tema da emenda seguinte; o desenho concreto será outro pré-registo):

| Resultado | Emenda seguinte |
|---|---|
| H1 suportada | ganho híbrido (η₀/n₀) — não ontológico, aplicado aos dois lados |
| H2 suportada | LL (folhas lineares) — idem |
| H1 e H2 não suportadas, H3 artefacto dominante | não se mexe no `O_soft` nem nas LL; o foco passa à potência da porta D1 (K, amostra de fidelidade) e ao mecanismo ontológico |

Mais de uma pode verificar-se; a ordem de ataque segue a magnitude de `D_S` e `D_LL`.

## O que fica proibido
- Mudar seeds, configurações, datasets, métricas ou regras depois de começar a correr.
- Repetir execuções para mudar um resultado.
- Excluir unidades.
- Alterar o núcleo neste passo.
- Apresentar o resultado como confirmatório ou como ganho ontológico.
