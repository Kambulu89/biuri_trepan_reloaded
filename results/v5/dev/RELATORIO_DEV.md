# v4.5 DEV: resultado da campanha

220 unidades. Média e, entre parênteses, limite inferior unilateral a 95 %.

## f1_blocks: CUMPRE

| Regra | Accuracy (pp) | Fidelidade (pp) | Cumpre |
|---|---|---|---|
| ganho sobre base_v4 em A | +1.07 (≥ +0.15) | +1.45 (≥ +0.09) | sim |
| não-inferior em B | +0.00 (≥ +0.00) | +0.00 (≥ +0.00) | sim |
| não-inferior em C | +0.00 (≥ +0.00) | +0.00 (≥ +0.00) | sim |
| não-inferior em D | +0.00 (≥ +0.00) | +0.00 (≥ +0.00) | sim |
| tempo em A | 0.73× | — | sim |

## f2_refine: CUMPRE

| Regra | Accuracy (pp) | Fidelidade (pp) | Cumpre |
|---|---|---|---|
| ganho sobre base_v4 em B | +1.47 (≥ +1.34) | +1.67 (≥ +1.54) | sim |
| ganho sobre v4_nodes em B | +0.69 (≥ +0.56) | +0.82 (≥ +0.69) | sim |
| não-inferior em A | +0.33 (≥ +0.25) | +0.64 (≥ +0.52) | sim |
| não-inferior em C | +0.13 (≥ -0.00) | +1.09 (≥ +0.78) | sim |
| não-inferior em D | +0.04 (≥ -0.13) | +0.10 (≥ -0.10) | sim |
| tempo em B | 1.32× | — | sim |

## f2_soft: CUMPRE

| Regra | Accuracy (pp) | Fidelidade (pp) | Cumpre |
|---|---|---|---|
| ganho sobre base_v4 em B | +0.03 (≥ +0.00) | +0.04 (≥ +0.02) | sim |
| não-inferior em A | +0.00 (≥ -0.00) | -0.00 (≥ -0.00) | sim |
| não-inferior em C | +0.01 (≥ -0.01) | +0.07 (≥ +0.03) | sim |
| não-inferior em D | +0.01 (≥ +0.00) | +0.01 (≥ +0.00) | sim |
| tempo em B | 1.10× | — | sim |

## v45: CUMPRE

| Regra | Accuracy (pp) | Fidelidade (pp) | Cumpre |
|---|---|---|---|
| não-inferior em A | +1.29 (≥ +0.37) | +2.10 (≥ +0.73) | sim |
| não-inferior em B | +1.47 (≥ +1.34) | +1.68 (≥ +1.55) | sim |
| não-inferior em C | +0.15 (≥ +0.02) | +1.17 (≥ +0.86) | sim |
| não-inferior em D | +0.05 (≥ -0.13) | +0.10 (≥ -0.10) | sim |
| tempo em A+B | 1.44× | — | sim |

## Decisão

Frentes aprovadas: f1_blocks, f2_refine, f2_soft. v4.5 = `v45`.

## Médias por braço e grupo

| Braço | A acc / fid | B acc / fid | C acc / fid | D acc / fid | nós (média) |
|---|---|---|---|---|---|
| mlp_original | 81.04 / 100.00 | 91.98 / 100.00 | 54.72 / 100.00 | 97.05 / 100.00 | nan |
| c45 | 78.15 / 89.23 | 68.96 / 69.66 | 53.68 / 59.57 | 89.88 / 90.35 | nan |
| trepan_original | 78.64 / 89.87 | 69.13 / 69.96 | 53.97 / 69.22 | 90.12 / 90.44 | nan |
| base_v4 | 78.81 / 90.83 | 80.33 / 81.36 | 54.16 / 71.46 | 93.01 / 93.87 | 62.9 |
| v4_nodes | 78.89 / 91.09 | 81.11 / 82.21 | 54.33 / 72.23 | 93.15 / 93.97 | 76.9 |
| f1_blocks | 79.87 / 92.28 | 80.33 / 81.36 | 54.16 / 71.46 | 93.01 / 93.87 | 61.0 |
| f2_refine | 79.13 / 91.47 | 81.79 / 83.04 | 54.29 / 72.55 | 93.06 / 93.96 | 78.1 |
| f2_soft | 78.81 / 90.83 | 80.36 / 81.40 | 54.17 / 71.53 | 93.02 / 93.87 | 62.9 |
| v45 | 80.09 / 92.93 | 81.80 / 83.05 | 54.31 / 72.63 | 93.06 / 93.97 | 75.5 |
