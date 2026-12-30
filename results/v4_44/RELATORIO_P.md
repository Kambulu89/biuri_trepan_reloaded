# Confirmação 4.4, família P (reconstruída só dos brutos)

120 unidades: 12 datasets × 10 sementes, teste externo.

## Hipóteses
| hipótese | contraste | Δacc pp [IC 95 % bootstrap] | p | Δfid pp [IC 95 %] | p | limites inferiores acc / fid | datasets ganhos acc / fid | resultado |
|---|---|---|---|---|---|---|---|---|
| P1 | base_v4 − trepan_original | +1.76 [+0.69; +3.24] | 0.0017 | +2.29 [+0.94; +4.18] | 0.0002 | +0.51 / +0.67 | 11 / 12 | suportada |
| P2 | base_v4 − c45 | +0.66 [-0.17; +1.49] | 0.0881 | +2.38 [+1.38; +3.51] | 0.0002 | -0.14 / +1.36 | 9 / 12 | não suportada |

**Consequência (§7):** a base v4 supera o TREPAN Original; a superioridade sobre o C4.5 não ficou demonstrada.

S1 decide-se pelos limites inferiores (> −1 pp); as outras pelos p (≤ 0,05), nas duas métricas.

## Por dataset (média das sementes, descritivo): accuracy / fidelidade, %
| dataset | mlp_original | c45 | trepan_original | base_v4 |
|---|---|---|---|---|
| car_evaluation | 99.81 / 100.00 | 97.06 / 97.15 | 99.31 / 99.49 | 99.47 / 99.51 |
| banknote_authentication | 100.00 / 100.00 | 98.31 / 98.31 | 98.52 / 98.52 | 99.29 / 99.29 |
| spambase | 93.09 / 100.00 | 91.70 / 92.14 | 90.07 / 91.26 | 91.26 / 92.46 |
| statlog_vehicle_silhouettes | 82.78 / 100.00 | 72.36 / 72.97 | 66.84 / 67.26 | 75.47 / 78.58 |
| online_shoppers_purchasing_intention | 87.86 / 100.00 | 88.68 / 92.06 | 89.05 / 95.38 | 88.82 / 95.50 |
| dry_bean | 92.72 / 100.00 | 90.21 / 93.15 | 88.97 / 91.86 | 91.84 / 96.07 |
| steel_plates_faults | 74.51 / 100.00 | 72.04 / 70.76 | 67.57 / 69.96 | 70.10 / 72.41 |
| image_segmentation | 97.57 / 100.00 | 95.17 / 95.04 | 92.84 / 93.33 | 95.59 / 96.11 |
| bank_marketing | 88.75 / 100.00 | 88.60 / 95.99 | 88.64 / 99.01 | 88.85 / 99.25 |
| rice_cammeo_osmancik | 92.71 / 100.00 | 92.24 / 97.89 | 92.33 / 97.92 | 92.54 / 98.64 |
| phishing_websites | 93.32 / 100.00 | 93.67 / 93.95 | 91.57 / 92.95 | 92.27 / 94.06 |
| magic_gamma_telescope | 86.36 / 100.00 | 82.94 / 87.30 | 84.10 / 90.90 | 85.36 / 93.43 |

## Métricas complementares (médias sobre todas as unidades, descritivo)
| braço | balanced accuracy | precision macro | recall macro | macro-F1 | nós | literais |
|---|---|---|---|---|---|---|
| mlp_original | 86.43 | 88.79 | 86.43 | 86.78 | – | – |
| c45 | 84.74 | 86.14 | 84.74 | 85.02 | 160.35 | – |
| trepan_original | 82.55 | 84.72 | 82.55 | 82.82 | 50.47 | – |
| base_v4 | 84.76 | 86.53 | 84.76 | 84.98 | 47.33 | 68.0 |

MLP ≥ base_v4 em accuracy: 96/120.
