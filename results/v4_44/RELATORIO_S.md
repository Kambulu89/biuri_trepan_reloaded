# Confirmação 4.4, família S (reconstruída só dos brutos)

120 unidades: 12 datasets × 10 sementes, teste externo.

## Hipóteses
| hipótese | contraste | Δacc pp [IC 95 % bootstrap] | p | Δfid pp [IC 95 %] | p | limites inferiores acc / fid | datasets ganhos acc / fid | resultado |
|---|---|---|---|---|---|---|---|---|
| S1 | v4_owl − base_v4 | +0.03 [-0.10; +0.19] | 0.4473 | +0.01 [-0.04; +0.08] | 0.5098 | -0.11 / -0.05 | 5 / 4 | suportada |
| S2 | v4_owl − permutada (média de 3) | +0.03 [-0.10; +0.20] | 0.5605 | +0.05 [-0.04; +0.17] | 0.6191 | -0.11 / -0.06 | 5 / 4 | não suportada |
| S3 | v4_owl − base_v4 | +0.03 [-0.10; +0.19] | 0.4473 | +0.01 [-0.04; +0.08] | 0.5098 | -0.11 / -0.05 | 5 / 4 | não testada (descritivo) |

**Consequência (§7):** ganho da ontologia não demonstrado; a 3b continua opção desligada.

S1 decide-se pelos limites inferiores (> −1 pp); as outras pelos p (≤ 0,05), nas duas métricas.

## Por dataset (média das sementes, descritivo): accuracy / fidelidade, %
| dataset | mlp_original | c45 | trepan_original | base_v4 | v4_owl | v4_perm0 | v4_perm1 | v4_perm2 | v4_mlp |
|---|---|---|---|---|---|---|---|---|---|
| car_evaluation | 99.81 / 100.00 | 97.06 / 97.15 | 99.31 / 99.49 | 99.47 / 99.51 | 99.47 / 99.51 | 99.47 / 99.51 | 99.47 / 99.51 | 99.47 / 99.51 | 99.47 / 99.51 |
| banknote_authentication | 100.00 / 100.00 | 98.31 / 98.31 | 98.52 / 98.52 | 99.29 / 99.29 | 99.29 / 99.29 | 99.29 / 99.29 | 99.29 / 99.29 | 99.29 / 99.29 | 99.29 / 99.29 |
| spambase | 93.09 / 100.00 | 91.70 / 92.14 | 90.07 / 91.26 | 91.26 / 92.46 | 90.98 / 92.52 | 91.36 / 92.44 | 91.31 / 92.41 | 91.49 / 92.73 | 91.27 / 92.47 |
| statlog_vehicle_silhouettes | 82.78 / 100.00 | 72.36 / 72.97 | 66.84 / 67.26 | 75.47 / 78.58 | 76.23 / 78.92 | 75.85 / 78.73 | 75.00 / 78.16 | 75.33 / 77.88 | 75.38 / 78.87 |
| online_shoppers_purchasing_intention | 87.86 / 100.00 | 88.68 / 92.06 | 89.05 / 95.38 | 88.82 / 95.50 | 88.93 / 95.38 | 88.94 / 95.57 | 88.98 / 95.48 | 88.90 / 95.59 | 88.86 / 95.55 |
| dry_bean | 92.72 / 100.00 | 90.21 / 93.15 | 88.97 / 91.86 | 91.84 / 96.07 | 91.89 / 96.12 | 91.75 / 96.15 | 91.78 / 96.15 | 91.89 / 96.12 | 91.75 / 96.10 |
| steel_plates_faults | 74.51 / 100.00 | 72.04 / 70.76 | 67.57 / 69.96 | 70.10 / 72.41 | 70.31 / 72.45 | 70.58 / 72.39 | 70.16 / 72.28 | 70.35 / 72.39 | 70.29 / 72.49 |
| image_segmentation | 97.57 / 100.00 | 95.17 / 95.04 | 92.84 / 93.33 | 95.59 / 96.11 | 95.21 / 95.98 | 95.02 / 95.71 | 95.25 / 96.00 | 95.31 / 95.92 | 95.38 / 96.19 |
| bank_marketing | 88.75 / 100.00 | 88.60 / 95.99 | 88.64 / 99.01 | 88.85 / 99.25 | 88.79 / 99.24 | 88.86 / 99.22 | 88.74 / 99.23 | 88.82 / 99.31 | 88.80 / 99.30 |
| rice_cammeo_osmancik | 92.71 / 100.00 | 92.24 / 97.89 | 92.33 / 97.92 | 92.54 / 98.64 | 92.54 / 98.64 | 92.54 / 98.64 | 92.54 / 98.64 | 92.53 / 98.65 | 92.54 / 98.64 |
| phishing_websites | 93.32 / 100.00 | 93.67 / 93.95 | 91.57 / 92.95 | 92.27 / 94.06 | 92.31 / 94.05 | 92.17 / 93.98 | 92.34 / 94.14 | 92.42 / 94.26 | 92.30 / 94.21 |
| magic_gamma_telescope | 86.36 / 100.00 | 82.94 / 87.30 | 84.10 / 90.90 | 85.36 / 93.43 | 85.30 / 93.39 | 85.36 / 93.40 | 85.36 / 93.40 | 85.36 / 93.37 | 85.35 / 93.36 |

## Métricas complementares (médias sobre todas as unidades, descritivo)
| braço | balanced accuracy | precision macro | recall macro | macro-F1 | nós | literais |
|---|---|---|---|---|---|---|
| mlp_original | 86.43 | 88.79 | 86.43 | 86.78 | – | – |
| c45 | 84.74 | 86.14 | 84.74 | 85.02 | 160.35 | – |
| trepan_original | 82.55 | 84.72 | 82.55 | 82.82 | 50.47 | – |
| base_v4 | 84.76 | 86.53 | 84.76 | 84.98 | 47.33 | 68.0 |
| v4_owl | 84.80 | 86.52 | 84.80 | 85.01 | 46.70 | 66.7 |
| v4_perm0 | 84.83 | 86.67 | 84.83 | 85.10 | 47.30 | 67.5 |
| v4_perm1 | 84.74 | 86.41 | 84.74 | 84.92 | 46.98 | 67.3 |
| v4_perm2 | 84.80 | 86.57 | 84.80 | 85.02 | 47.12 | 67.4 |
| v4_mlp | 84.78 | 86.49 | 84.78 | 84.99 | 47.10 | 67.7 |

MLP ≥ v4_owl em accuracy: 98/120.

Hierarquia conjunta com `v4_owl` (todas as 120 unidades, descritivo): HIERARCHY_INFEASIBLE 79, JOINT_HIERARCHY_SATISFIED 19, NOT_SATISFIED 14, TRADEOFF 8.

A família S tem o seu próprio 5 %, separado da família P.
