# Manifest v2 — Fase 3c: λ por nó (decaimento por profundidade e cobertura) — resultados

Âmbito exato: implementação + execução real (fluxo da GUI, MLP real, UTI sintético, 5 sementes DEV, dev=210, teste=90; exploratório, `LOW_POWER`). Dados brutos: `validation/benchmark/reloaded_v2_phase3c/unit_seed*.json`.

## Implementado
* `TrepanReloadedClassifier(semantic_lambda_schedule=None|'depth_decay'|'coverage', semantic_lambda_gamma=0.7)`: `λ(n) = λ₀·γ^profundidade(n)` ou `λ(n) = λ₀·c(n)`, com `c(n)` = fração das features **com variação nas linhas reais do nó** que têm suporte ontológico (peso ≠ 1, grupo com ≥ 2 membros ou relação). O λ do nó entra em todos os termos que já escalavam com λ (α, β, expoente do peso, coesão de grupo, oportunidade semântica do EFSR, prioridade do nó). `schedule=None` ⇒ comportamento anterior bit a bit.
* Estágio Λ: **8 candidatos + Original** (6 constantes: λ₀∈{0,25; 0,5; 1}×{histórica, `bounded`}; `depth_decay` com λ₀=1, γ=0,7; `coverage` com λ₀=1), configuráveis (`lambda_stage_schedules`).
* **Contratos (24 testes novos em `tests/test_lambda_schedules.py` + 2 no estágio):** λ₀=0 ≡ Original (regras, previsões, consultas, fluxo exato ao oráculo, estado S2) nas duas famílias, 4 cenários ontológicos × 2 sementes; `schedule=None` e `γ=1` ≡ λ constante; valores de λ(n) exatos e monótonos; cobertura só conta features variáveis e suportadas; validação de parâmetros. A suite EQ/golden anterior (249 testes) continua verde.

## Orçamento do estágio Λ com a grelha maior (execução real)
| semente | candidatos (ajustes) | Λ físico 3c | Λ físico 3b | ×3b | Λ/alvo 28·q_O | R total/alvo | ≤ B_max (2,0 M) | acertos cache | K |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 8 (27) | 658,186 | 568,039 | ×1.16 | 0.62 | 0.65 | True | 68 % | 3 |
| 7 | 8 (27) | 56,316 | 53,595 | ×1.05 | 0.21 | 0.25 | True | 73 % | 3 |
| 123 | 8 (27) | 136,597 | 124,112 | ×1.10 | 0.55 | 0.59 | True | 73 % | 3 |
| 2024 | 8 (27) | 700,594 | 608,569 | ×1.15 | 0.65 | 0.69 | True | 66 % | 3 |
| 11 | 8 (27) | 328,370 | 285,606 | ×1.15 | 0.63 | 0.67 | True | 68 % | 3 |

Máximo físico observado: 700,594 linhas (< 2,0 M = 35 % de `B_max`); o estágio ficou sempre abaixo da referência-alvo `28·q_O` (0,21–0,65) e a regra de K manteve K=3 em todas as sementes. Acrescentar 2 candidatos (+33 % de ajustes) custou ×1,05–×1,16 linhas físicas face à 3b, porque a cache absorve a maior parte do crescimento.

## Tabela das 5 sementes (diferenças em pp no teste de 90 linhas; `*` = limite inferior bootstrap > 0)
| semente | estado | escolhido | K (motivo) | linhas físicas Λ | lógicas Λ | acertos cache | alvo 28·q_O | Λ/alvo | R total (Λ+final) | O_T,tuned total (variantes) | R≥O_T acc,fid (diff pp) | R≥O_T,tuned acc,fid (diff pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | SELECTED_SEMANTIC | reloaded_decay_l1_g0.7 | 3 (k_requested) | 658,186 | 2,034,041 | 68 % | 1,067,332 | 0.62 | 696,492 | 631,130 (5; excesso 0) | -2.2, +6.7* | -1.1, +10.0* |
| 7 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 56,316 | 206,971 | 73 % | 261,996 | 0.21 | 65,673 | 61,194 (5; excesso 0) | +0.0, +0.0 | +7.8*, -1.1 |
| 123 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 136,597 | 498,147 | 73 % | 246,624 | 0.55 | 145,405 | 141,849 (5; excesso 0) | +0.0, +0.0 | +1.1, +7.8* |
| 2024 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 700,594 | 2,034,143 | 66 % | 1,070,132 | 0.65 | 738,813 | 625,766 (5; excesso 0) | +0.0, +0.0 | -3.3, -1.1 |
| 11 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 328,370 | 1,024,345 | 68 % | 520,212 | 0.63 | 346,949 | 303,748 (5; excesso 0) | +0.0, +0.0 | +1.1, -1.1 |

acc_vs_O: média -0.44 pp; min -2.2; max +0.0; n=5
fid_vs_O: média +1.33 pp; min +0.0; max +6.7; n=5
acc_vs_T: média +1.11 pp; min -3.3; max +7.8; n=5
fid_vs_T: média +2.89 pp; min -1.1; max +10.0; n=5

## Leitura honesta
* **Semente 42: `SELECTED_SEMANTIC` (`reloaded_decay_l1_g0.7`)**, a única seleção semântica. No teste, R vs `O_T`: **acurácia −2,2 pp** (limite inferior −7,8) e **fidelidade +6,7 pp** (estrita, limite inferior +1,1); vs `O_T,tuned` (mesmas linhas físicas): acurácia −1,1 pp, fidelidade +10,0 pp (estrita). Vs C4.5 (só relato): acurácia +5,6 pp (limite inferior 0,0, não estrita), fidelidade +3,3 pp. Como a acurácia piora face ao Original, é um **compromisso** (`TRADEOFF`), **nunca um sucesso** (CLAUDE.md §2); complexidade: R 29 nós internos / profundidade 8 / 167 literais vs `O_T` 20 / 7 / 105.
* Nas sementes 7, 123, 2024, 11 todos os candidatos ficaram fora da porta (`MIRRORED_ORIGINAL`): R ≡ O_T por construção. Nas sementes 7 e 123 R vs `O_T,tuned` mostra +7,8* (acurácia) e +7,8* (fidelidade) respetivamente, mas isso mede a variação do próprio Original ajustado, não um efeito da ontologia (R ≡ O_T).
* **Ajuste final do Reloaded (λ>0) com cache, pela primeira vez medido no pipeline real (semente 42):** linhas lógicas 79 495 → **físicas 38 306 (acertos 52 %)**; o ajuste final do Reloaded custou 1,005× o do Original (38 306 vs 38 119) — o «≈ 2,1×» da 3a era a dupla consulta `predict`+`predict_proba`, agora colapsada.
* Uma só seleção semântica em 5 unidades, com compromisso, em dados já observados: **não** sustenta conclusões sobre a ontologia; serve para validar a mecânica e o orçamento.
* Artefacto do meu driver corrigido durante a 3c: o ajuste final com λ>0 usa o oráculo envolvido na cache e o driver perdia a fábrica de oráculo aninhado (levando a `INSUFFICIENT_EVIDENCE` espúrio na semente 42); o driver passou a desembrulhar o oráculo e só a semente 42 foi repetida (as outras 4 não são afetadas: terminaram espelhadas).
