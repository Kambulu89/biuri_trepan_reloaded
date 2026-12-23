# P3-v2 — relatório (reconstruído só dos brutos)

Execuções: 80/80; graus de liberdade 72.

## Contraste primário
| R(ontologia certa) − | Δacc pp [limites unilaterais 95 %] | Δfid pp | limite inferior > 0 nas duas |
|---|---|---|---|
| ontologia permutada (média de 3) | +3.55 [+3.03; +4.07] | +3.46 [+2.92; +3.99] | sim |

**Veredicto: SUPORTADA, médias ≥ 2 pp → a 4.1-c avança com 1b e 3b**

## Secundários (ordem fixa)
| R(ontologia certa) − | Δacc pp [limites unilaterais 95 %] | Δfid pp | limite inferior > 0 nas duas |
|---|---|---|---|
| Original equivalente | +4.89 [+4.13; +5.64] | +4.90 [+4.16; +5.64] | sim |
| grupos aleatórios | +2.98 [+2.40; +3.56] | +2.76 [+2.19; +3.33] | sim |
| engenharia convencional | +0.00 [+0.00; +0.00] | +0.00 [+0.00; +0.00] | não |

## Contraste primário por configuração (descritivo; 10 execuções cada, sem veredicto próprio)
| configuração | Δacc pp [limites unilaterais 95 %] | Δfid pp | execuções com Δacc > 0 / Δfid > 0 |
|---|---|---|---|
| p3v2_n400_r1_k2 | +4.05 [+2.84; +5.26] | +4.08 [+2.52; +5.64] | 9/10 e 9/10 |
| p3v2_n400_r1_k3 | +5.46 [+2.79; +8.12] | +5.78 [+3.20; +8.36] | 9/10 e 8/10 |
| p3v2_n400_r4_k2 | +1.63 [+0.33; +2.92] | +1.82 [+0.71; +2.93] | 8/10 e 9/10 |
| p3v2_n400_r4_k3 | +4.69 [+3.71; +5.68] | +4.23 [+2.91; +5.56] | 10/10 e 10/10 |
| p3v2_n1200_r1_k2 | +3.47 [+1.55; +5.38] | +3.60 [+1.77; +5.43] | 9/10 e 9/10 |
| p3v2_n1200_r1_k3 | +4.15 [+2.01; +6.28] | +3.75 [+1.37; +6.14] | 8/10 e 6/10 |
| p3v2_n1200_r4_k2 | +2.38 [+1.26; +3.50] | +2.03 [+1.17; +2.88] | 9/10 e 9/10 |
| p3v2_n1200_r4_k3 | +2.58 [+1.98; +3.18] | +2.38 [+1.89; +2.87] | 10/10 e 10/10 |

Configurações com média positiva nas duas métricas: **8/8**.

## Por fator (descritivo)
| R(ontologia certa) − | Δacc pp [limites unilaterais 95 %] | Δfid pp | limite inferior > 0 nas duas |
|---|---|---|---|
| n=400 | +3.96 [+3.19; +4.73] | +3.98 [+3.18; +4.78] | sim |
| n=1200 | +3.14 [+2.42; +3.87] | +2.94 [+2.21; +3.67] | sim |
| r=1:1 | +4.28 [+3.34; +5.22] | +4.30 [+3.32; +5.28] | sim |
| r=4:1 | +2.82 [+2.35; +3.30] | +2.61 [+2.16; +3.07] | sim |
| K=2 | +2.88 [+2.23; +3.54] | +2.88 [+2.24; +3.52] | sim |
| K=3 | +4.22 [+3.39; +5.05] | +4.04 [+3.16; +4.91] | sim |

## Braços (médias, descritivo)
| braço | acc | fid | nós | features semânticas | z |
|---|---|---|---|---|---|
| mlp_original | 79.58 | 100.00 | – | – | – |
| c45 | 70.57 | 72.63 | 101.1 | – | – |
| trepan_original | 69.92 | 73.52 | 36.0 | 0.0 | – |
| r_to | 74.81 | 78.41 | 37.6 | 2.5 | 24.2 a 31.2 |
| r_to_permc0 | 71.30 | 74.93 | 37.8 | 2.8 | -1.6 a 0.6 |
| r_to_permc1 | 71.25 | 74.98 | 37.8 | 3.0 | -1.8 a 0.3 |
| r_to_permc2 | 71.23 | 74.96 | 37.5 | 2.9 | -1.3 a 0.2 |
| r_to_randc | 71.83 | 75.65 | 37.0 | 2.9 | -1.9 a 2.9 |
| r_to_conv | 74.81 | 78.41 | 37.6 | 2.5 | 24.2 a 31.2 |

Grupos verdadeiros recuperados pela engenharia convencional: média 8.0 de 8.

Estudo sintético: mostra se o mecanismo distingue a ontologia certa; não mostra ganho em dados reais.
