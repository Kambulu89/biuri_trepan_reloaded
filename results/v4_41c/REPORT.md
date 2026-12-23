# Campanha DEV 4.1-c — relatório (reconstruído só dos brutos)

## E1: conceitos invisíveis à correlação (80 execuções)

### Família 3b (E1): +3b menos…
| hipótese | referência | Δacc pp [limites unilaterais 95 %] | Δfid pp | resultado |
|---|---|---|---|---|
| B1 | permutada (média de 3) | +17.59 [+16.89; +18.29] | +8.39 [+8.00; +8.79] | suportada |
| B2 | O_gmm | +18.91 [+18.06; +19.75] | +9.71 [+9.11; +10.31] | suportada |
| B3 | aleatória | +17.23 [+16.44; +18.01] | +7.97 [+7.51; +8.42] | suportada |
| B3 | Spearman | +17.22 [+16.47; +17.98] | +8.13 [+7.70; +8.56] | suportada |
| B4 | grupos pelas derivadas do MLP | +2.76 [+1.99; +3.54] | +0.38 [+0.09; +0.66] | suportada |
| B5 | procura livre (+3a) | +3.59 [+2.81; +4.37] | +0.36 [+0.06; +0.65] | suportada |

Contra O_gmm, face ao efeito mínimo de interesse (2 pp): médias ≥ 2 pp nas duas métricas.

### Família 3a (E1): +3a menos…
| hipótese | referência | Δacc pp [limites unilaterais 95 %] | Δfid pp | resultado |
|---|---|---|---|---|
| A1 | O_gmm | +15.32 [+14.44; +16.20] | +9.36 [+8.79; +9.92] | suportada |

Contra O_gmm, face ao efeito mínimo de interesse (2 pp): médias ≥ 2 pp nas duas métricas.

### +3b menos O_gmm por configuração (descritivo, 10 execuções cada)
| configuração | Δacc pp | Δfid pp | execuções > 0 (acc / fid) |
|---|---|---|---|
| e1_n300_k2_c0 | +12.67 [+8.83; +16.51] | +6.29 [+3.73; +8.84] | 10/10 e 10/10 |
| e1_n300_k2_c1 | +11.14 [+7.72; +14.56] | +6.79 [+4.51; +9.07] | 10/10 e 10/10 |
| e1_n300_k3_c0 | +22.76 [+20.05; +25.47] | +10.86 [+8.99; +12.74] | 10/10 e 10/10 |
| e1_n300_k3_c1 | +23.33 [+20.27; +26.39] | +10.56 [+8.04; +13.08] | 10/10 e 10/10 |
| e1_n900_k2_c0 | +17.61 [+14.79; +20.43] | +7.95 [+6.74; +9.15] | 10/10 e 10/10 |
| e1_n900_k2_c1 | +19.13 [+18.06; +20.20] | +11.63 [+10.31; +12.94] | 10/10 e 10/10 |
| e1_n900_k3_c0 | +23.22 [+21.83; +24.61] | +11.77 [+10.35; +13.20] | 10/10 e 10/10 |
| e1_n900_k3_c1 | +21.39 [+20.17; +22.62] | +11.85 [+10.77; +12.94] | 10/10 e 10/10 |

### +3b menos grupos pelas derivadas do MLP, por configuração (descritivo, 10 execuções cada)
| configuração | Δacc pp | Δfid pp | execuções > 0 (acc / fid) |
|---|---|---|---|
| e1_n300_k2_c0 | +6.84 [+3.18; +10.51] | +0.91 [-0.49; +2.30] | 8/10 e 6/10 |
| e1_n300_k2_c1 | +3.94 [+1.26; +6.63] | +0.91 [-0.60; +2.43] | 9/10 e 4/10 |
| e1_n300_k3_c0 | +3.64 [+1.36; +5.93] | +0.48 [+0.04; +0.92] | 9/10 e 9/10 |
| e1_n300_k3_c1 | +5.43 [+1.20; +9.66] | -0.12 [-1.20; +0.95] | 7/10 e 3/10 |
| e1_n900_k2_c0 | +0.34 [-0.35; +1.03] | +0.19 [-0.23; +0.62] | 3/10 e 4/10 |
| e1_n900_k2_c1 | +0.91 [-0.13; +1.95] | +0.46 [-0.11; +1.03] | 5/10 e 4/10 |
| e1_n900_k3_c0 | +0.62 [-0.40; +1.63] | +0.18 [-0.17; +0.53] | 4/10 e 2/10 |
| e1_n900_k3_c1 | +0.38 [-0.13; +0.89] | +0.03 [-0.22; +0.28] | 5/10 e 5/10 |

### Braços (médias, descritivo)
| braço | acc | fid | nós | literais | cortes oblíquos |
|---|---|---|---|---|---|
| mlp_original | 74.11 | 100.00 | – | – | – |
| c45 | 62.17 | 62.90 | 133.0 | – | – |
| trepan_original | 66.71 | 67.99 | 34.2 | – | – |
| o_gmm | 65.48 | 67.10 | 36.3 | 49.6 | 0.0 |
| g_3a | 80.80 | 76.45 | 28.8 | 42.7 | 11.7 |
| g_3b | 84.39 | 76.81 | 26.5 | 38.2 | 8.6 |
| g_3b_perm0 | 66.72 | 68.29 | 35.6 | 50.0 | 4.7 |
| g_3b_perm1 | 66.85 | 68.56 | 35.0 | 48.9 | 4.6 |
| g_3b_perm2 | 66.83 | 68.40 | 35.4 | 49.3 | 4.7 |
| g_3b_rand | 67.16 | 68.84 | 34.5 | 48.1 | 4.9 |
| g_3b_spearman | 67.17 | 68.68 | 35.1 | 49.1 | 4.1 |
| g_3b_oracle | 81.63 | 76.43 | 28.3 | 40.9 | 9.5 |

Hierarquia global com +3b como Reloaded (todas as 80 unidades): HIERARCHY_INFEASIBLE 2, JOINT_HIERARCHY_SATISFIED 76, TRADEOFF 2. MLP ≥ +3b em accuracy: 3/80.

Conceitos recuperados (de 8): Spearman 0.0; derivadas do MLP 0.5. Cortes oblíquos dentro de um só conceito verdadeiro: +3a 38 %; derivadas 66 %; +3b 100 %.

## E3: dados reais DEV, em H (20 execuções; 4 datasets já observados, nunca confirmatório)

| braço − O_gmm | Δacc pp [IC 95 %] | Δfid pp | não inferior (−1 pp) |
|---|---|---|---|
| g_3a | +1.08 [+0.00; +2.15] | +1.74 [+0.65; +2.73] | sim |
| g_3b | +1.05 [-0.24; +2.24] | +0.92 [-0.60; +2.45] | sim |
| g_3b_perm0 | +0.66 [-0.19; +1.76] | +0.33 [-0.40; +1.07] | sim |
| g_3b_oracle | +1.04 [+0.33; +1.56] | +1.05 [-0.48; +2.38] | sim |

| dataset | +3a Δacc / Δfid | +3b Δacc / Δfid |
|---|---|---|
| breast_cancer | +1.87 / +1.50 | +1.12 / +1.12 |
| digits | +2.43 / +2.61 | +2.61 / +3.03 |
| iris | +0.00 / +2.86 | -0.71 / +0.71 |
| wine | +0.00 / -0.00 | +1.18 / -1.18 |

Teste externo (descritivo):

### Braços (médias, descritivo)
| braço | acc | fid | nós | literais | cortes oblíquos |
|---|---|---|---|---|---|
| mlp_original | 96.31 | 100.00 | – | – | – |
| c45 | 91.74 | 91.38 | 51.2 | – | – |
| trepan_original | 91.13 | 91.87 | 76.3 | – | – |
| o_gmm | 92.48 | 92.32 | 78.6 | 87.4 | 0.0 |
| g_3a | 93.13 | 93.36 | 77.6 | 112.2 | 33.1 |
| g_3b | 93.66 | 94.11 | 80.8 | 110.7 | 29.4 |
| g_3b_perm0 | 93.09 | 94.14 | 79.1 | 110.5 | 32.2 |
| g_3b_oracle | 94.29 | 94.03 | 77.6 | 109.3 | 30.8 |

Hierarquia global com +3b como Reloaded (todas as 20 unidades): HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 2, TRADEOFF 2. MLP ≥ +3b em accuracy: 15/20.

## E2: restrições afirmadas na OWL (80 execuções)

### Família 1b (E2): +1b menos…
| hipótese | referência | Δacc pp [limites unilaterais 95 %] | Δfid pp | resultado |
|---|---|---|---|---|
| P1 | O_gmm | +0.41 [-0.14; +0.97] | +0.37 [+0.13; +0.60] | não suportada |
| P2 | permutada (média de 3) | +0.37 [-0.11; +0.84] | +0.28 [+0.08; +0.48] | não testada (descritivo) |
| P3 | restrições aprendidas | -0.34 [-0.80; +0.13] | -0.06 [-0.24; +0.13] | não testada (descritivo) |

Contra O_gmm, face ao efeito mínimo de interesse (1 pp): alguma média < 1 pp; efeito ≥ 1 pp **excluído** em alguma métrica.

### +1b menos O_gmm por configuração (descritivo, 10 execuções cada)
| configuração | Δacc pp | Δfid pp | execuções > 0 (acc / fid) |
|---|---|---|---|
| e2_n300_d12_disjoint | +0.05 [-0.84; +0.94] | +0.46 [-0.11; +1.03] | 6/10 e 6/10 |
| e2_n300_d12_interval | +1.55 [+0.07; +3.03] | +0.90 [+0.48; +1.33] | 8/10 e 9/10 |
| e2_n300_d24_disjoint | -0.40 [-1.93; +1.13] | -0.18 [-1.09; +0.74] | 5/10 e 5/10 |
| e2_n300_d24_interval | +1.98 [-1.81; +5.77] | +1.73 [+0.13; +3.33] | 6/10 e 8/10 |
| e2_n900_d12_disjoint | -0.15 [-0.68; +0.38] | +0.04 [-0.27; +0.36] | 6/10 e 4/10 |
| e2_n900_d12_interval | +0.28 [-0.23; +0.80] | -0.04 [-0.25; +0.16] | 5/10 e 3/10 |
| e2_n900_d24_disjoint | +0.08 [-0.87; +1.04] | -0.07 [-0.32; +0.19] | 6/10 e 5/10 |
| e2_n900_d24_interval | -0.10 [-1.74; +1.54] | +0.07 [-0.18; +0.33] | 6/10 e 7/10 |

### Braços (médias, descritivo)
| braço | acc | fid | nós | literais | cortes oblíquos |
|---|---|---|---|---|---|
| mlp_original | 75.43 | 100.00 | – | – | – |
| c45 | 90.14 | 76.91 | 30.2 | – | – |
| trepan_original | 85.23 | 78.65 | 33.3 | – | – |
| o_gmm | 85.31 | 78.24 | 34.1 | 43.5 | 0.0 |
| g_1b | 85.73 | 78.61 | 34.0 | 42.7 | 0.0 |
| g_1b_perm0 | 85.40 | 78.36 | 34.7 | 44.5 | 0.0 |
| g_1b_perm1 | 85.36 | 78.30 | 34.5 | 44.0 | 0.0 |
| g_1b_perm2 | 85.32 | 78.32 | 33.5 | 42.7 | 0.0 |
| g_1b_learned | 86.06 | 78.66 | 34.6 | 43.1 | 0.0 |

Hierarquia global com +1b como Reloaded (todas as 80 unidades): HIERARCHY_INFEASIBLE 71, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 2, TRADEOFF 6. MLP ≥ +1b em accuracy: 3/80.

Axiomas aplicados: +1b 100 %; permutada 36 %.

## Consequências (§7)
- **3b:** entra no Reloaded v4: ganho além da engenharia convencional, neste cenário sintético
- **3a:** entra na base O_sel da 4.2, nos dois lados da comparação
- **1b:** P1 não suportada → desligada; efeito ≥ 1 pp excluído em alguma métrica

Três famílias a 5 %, sem correção entre famílias. E1 e E2 mostram o que acontece quando a ontologia é a estrutura real; não demonstram ganho em dados reais.
