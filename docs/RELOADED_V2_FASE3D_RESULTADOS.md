# Manifest v2 — Fase 3d: amostrador conjunto e beam como fatores comuns — resultados

Âmbito exato: implementação + (i) estudo de variância num mundo sintético de forma fechada (30 problemas × 5 sementes da árvore, teste de 4000 linhas, 7 células) e (ii) execução real das 5 sementes DEV da GUI (UTI sintético, dev=210, teste=90, MLP real) com `sampler='joint'` aplicado **igualmente** a `O_T`, `O_T,tuned` e `R`. Exploratório (`LOW_POWER`; dados já observados).

## Implementado
* `JointDistributionModel` (`core/trepan_original.py`), selecionado por `sampler='joint'` (omissão `'marginal'` = Original canónico): reservatório = linhas reais do modelo que satisfazem o caminho `C`; linha-base + *jitter* gaussiano de Silverman (só features contínuas); recorte ao intervalo observado (`VALUE_BOUND` derivado dos **dados**, igual nos dois braços; a ontologia não entra); rejeição de violações de `C`; se o reservatório condicionado tiver < `joint_min_rows` (8) linhas recua para o amostrador marginal e regista `sampler_audit_` (chamadas/linhas/recuos). Determinístico; nunca devolve linhas que violem `C`.
* `beam_width ∈ {1, 2, 4}` já existia; passa a ser tratado como factor. **O Original canónico do BIURI tem `beam_width=2` por omissão** (e não 1): o nível canónico do factorial é `(marginal, beam=2)`.
* Factores comuns: o `sampler` e o `beam_width` seguem para o Original, para todos os candidatos Reloaded, para o Original do caminho `mirror` e para o braço `O_T,tuned`; `coherent_sampling` e `sampler='joint'` são incompatíveis (ambos substituem o DrawInstance).
* **Contratos (23 testes em `tests/test_joint_sampler.py`):** Original canónico **inalterado por hash** (9 combinações problema × beam; âncora calculada antes da alteração; nível `sampler='marginal'` explícito ≡ omissão); amostras conjuntas respeitam `C` e os limites; preservam a dependência entre features (que as marginais anulam; ligeiramente atenuada pelo jitter); recuo registado; determinismo; **λ=0 ≡ Original em cada nível do factorial** (2 samplers × 3 beams: regras, previsões, fluxo exato ao oráculo); o caminho `mirror` herda os factores (mutação verificada: sem isso o teste falha).

## Variância estrutural de Δ(R − O_T) (meta do manifest: ≤ 1,0 pp; baseline 1,97 pp)
célula | SD total [IC90 bootstrap por problema] | SD dentro (aleatoriedade das consultas) [IC90]
marginal|1                 2.00 [1.81, 2.16] | 1.71 [1.53, 1.91]
marginal|2                 1.97 [1.77, 2.13] | 1.62 [1.44, 1.81]
marginal|4                 1.90 [1.73, 2.03] | 1.61 [1.43, 1.77]
joint|1                    2.39 [1.93, 2.78] | 1.77 [1.51, 2.07]
joint|2                    2.44 [2.02, 2.80] | 1.91 [1.64, 2.21]
joint|4                    2.44 [2.02, 2.83] | 1.93 [1.64, 2.24]
marginal|2|B2C_only_R      1.52 [1.34, 1.67] | 1.12 [0.98, 1.27]
ΔSD total (marginal|1 − marginal|2): +0.03 pp IC90 [-0.02, +0.09]
ΔSD total (marginal|4 − marginal|2): -0.07 pp IC90 [-0.15, +0.01]
ΔSD total (joint|1 − marginal|2): +0.43 pp IC90 [-0.02, +0.85]
ΔSD total (joint|2 − marginal|2): +0.47 pp IC90 [+0.08, +0.86]
ΔSD total (joint|4 − marginal|2): +0.48 pp IC90 [+0.08, +0.83]
ΔSD total (marginal|2|B2C_only_R − marginal|2): -0.44 pp IC90 [-0.64, -0.24]
heterogeneidade do efeito entre problemas (marginal|2): SD das médias = 1.22 pp; ruído esperado só de 5 sementes = 0.72 pp; heterogeneidade real ≈ 0.98 pp
marginal|2 SD dentro com média de m sementes (≈ w/√m): {1: np.float64(1.62), 3: np.float64(0.94), 5: np.float64(0.72)}
marginal|2|B2C_only_R SD dentro com média de m sementes (≈ w/√m): {1: np.float64(1.12), 3: np.float64(0.65), 5: np.float64(0.5)}

**Leitura:**
* A célula canónica `(marginal, beam 2)` reproduz exatamente o baseline anterior (SD total 1,97 pp).
* **O amostrador conjunto NÃO reduz a variância: piora-a** (SD total 2,39–2,44 pp; +0,47 pp, IC90 [+0,08; +0,86] face ao canónico). **O beam não tem efeito** (1,90–2,00 pp; diferenças com IC90 a incluir 0).
* A única alavanca que baixou a variância foi o **B2-C aplicado só ao Reloaded** (factor exploratório isolado, desligado por omissão): SD total 1,52 pp (−0,44 pp, IC90 [−0,64; −0,24]); dentro do problema 1,12 pp.
* **A meta «SD total ≤ 1,0 pp» não é atingível por factores de amostragem**: ≈ 1,0 pp do desvio entre problemas é **heterogeneidade real do efeito** (SD entre problemas do Δ médio 1,22 pp, dos quais ≈ 0,72 pp seriam só ruído de 5 sementes ⇒ heterogeneidade ≈ 0,98 pp), que não é variância a eliminar. A componente redutível é a **dentro do problema** (aleatoriedade das consultas): 1,62 pp no canónico, 1,12 pp com B2-C; com a média de m=3 sementes da árvore ≈ w/√3 ⇒ 0,94 pp (canónico) e 0,65 pp (B2-C) — estimativa analítica assuming independência entre sementes, não medida. **Proposta (a decidir):** redefinir a meta como «SD dentro do problema do Δ médio de m=3 sementes ≤ 1,0 pp».

## 5 sementes reais com `sampler='joint'` (factor comum; diferenças em pp no teste de 90 linhas; `*` = limite inferior > 0)
| semente | estado | escolhido | K (motivo) | linhas físicas Λ | lógicas Λ | acertos cache | alvo 28·q_O | Λ/alvo | R total (Λ+final) | O_T,tuned total (variantes) | R≥O_T acc,fid (diff pp) | R≥O_T,tuned acc,fid (diff pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 643,275 | 2,184,729 | 71 % | 1,067,360 | 0.60 | 681,395 | 630,559 (5; excesso 0) | +0.0, +0.0 | +4.4, +0.0 |
| 7 | SELECTED_SEMANTIC | reloaded_l1_bounded | 3 (k_requested) | 47,722 | 206,004 | 77 % | 240,520 | 0.20 | 56,583 | 50,779 (4; excesso 0) | +7.8, +12.2* | +1.1, +3.3 |
| 123 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 126,997 | 509,798 | 75 % | 244,272 | 0.52 | 135,721 | 115,770 (4; excesso 0) | +0.0, +0.0 | +1.1, +5.6 |
| 2024 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 668,928 | 2,231,808 | 70 % | 1,070,580 | 0.62 | 707,163 | 612,605 (5; excesso 0) | +0.0, +0.0 | +5.6, +1.1 |
| 11 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 324,973 | 1,077,080 | 70 % | 540,036 | 0.60 | 344,260 | 310,647 (5; excesso 0) | +0.0, +0.0 | +6.7, -2.2 |

acc_vs_O: média +1.56 pp; min +0.0; max +7.8; n=5
fid_vs_O: média +2.44 pp; min +0.0; max +12.2; n=5
acc_vs_T: média +3.78 pp; min +1.1; max +6.7; n=5
fid_vs_T: média +1.56 pp; min -2.2; max +5.6; n=5

* O factor altera o próprio Original (`O_T` acc/fid, marginal → joint): 42: 80,0/80,0 → 75,6/80,0; 7: 70,0/75,6 → 65,6/68,9; 123: 70,0/76,7 → 74,4/78,9; 2024: 63,3/81,1 → 68,9/71,1; 11: 71,1/84,4 → 65,6/74,4. Sem efeito sistemático (duas sementes melhoram, três pioram): consistente com o resultado sintético.
* **Semente 7 com `joint`: `SELECTED_SEMANTIC` (`reloaded_l1_bounded`)** e, no teste, R vs `O_T`: acurácia **+7,8 pp** (limite inferior 0,0, não estrita) e fidelidade **+12,2 pp** (estrita, limite inferior +4,4); vs `O_T,tuned` (mesmas linhas físicas): +1,1 pp / +3,3 pp (nenhuma estrita); vs C4.5 (só relato): acurácia +7,8 pp (limite inferior 0,0) e fidelidade +7,8 pp (limite inferior 0,0). Cumpre «≥» nas duas condições face ao `O_T` **nesta unidade**, com complexidade menor (R 13 nós internos, 65 literais vs 15 e 88 do `O_T`). É um único caso em 5, num dataset sintético, com teste de 90 linhas, sobre sementes DEV já observadas e **sem controlos** (ontologia permutada, grupos aleatórios, engenharia convencional): `observed_only`, **não** evidência de ganho atribuível à ontologia.
* As restantes 4 sementes terminaram `MIRRORED_ORIGINAL`. Orçamento: estágio Λ físico 48–669 mil (0,20–0,62 de `28·q_O`), sempre < `B_max`; acertos da cache 70–77 %; `O_T,tuned` sem excesso.
* Não capturei nas execuções reais a taxa de recuo do amostrador conjunto (no estudo sintético foi 0,0 % das linhas).

## Registo da 3c sob δ = 0,01 (leitura secundária, sem reexecutar; a decisão da 3c correu com δ = 0)
| semente | elegíveis sob δ=0,01 | melhor margem (LB acc / LB fid; Δ acc / Δ fid em pp) |
|---|---|---|
| 42 | `reloaded_l1`, `reloaded_decay_l1_g0.7`, `reloaded_coverage_l1` | `decay`: +0,0 / +5,2; +4,3 / +9,0 (já passa δ=0) |
| 7 | `l0.25`, `l0.25_bounded`, `l1_bounded` | `l1_bounded`: +0,5 / −0,5; +1,9 / +1,0 |
| 123 | nenhum | `decay`: −3,8 / +0,0; −0,5 / +3,3 |
| 2024 | nenhum | `l1_bounded`: −4,3 / −1,9; −0,5 / +2,4 |
| 11 | nenhum | `l1`: −2,9 / −1,4; +1,0 / +2,9 |
Máximos observados: LB acc +1,9 (semente 7 na 3b) e LB fid +5,2 (semente 42, `decay`).
