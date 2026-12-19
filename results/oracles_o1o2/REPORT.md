# Avaliação pré-registada O1/O2 — resultados primários (observed_only)

Unidades: 60 (pré-registadas: 60).

| configuração | métrica | factory | factory_balanced | optimized | O1 calibrated | O2 optimized_acc |
|---|---|---|---|---|---|---|
| n400_r1_k2 | accuracy | 89.60 | 89.60 | 91.60 | 89.60 | 91.40 |
| n400_r1_k2 | balanced_accuracy | 89.61 | 89.61 | 91.62 | 89.61 | 91.41 |
| n400_r1_k3 | accuracy | 81.40 | 81.40 | 81.40 | 81.40 | 82.60 |
| n400_r1_k3 | balanced_accuracy | 81.34 | 81.34 | 81.38 | 81.34 | 82.61 |
| n400_r4_k2 | accuracy | 90.00 | 90.20 | 90.60 | 90.20 | 90.80 |
| n400_r4_k2 | balanced_accuracy | 83.02 | 83.80 | 85.09 | 82.77 | 84.54 |
| n400_r4_k3 | accuracy | 85.20 | 79.60 | 85.80 | 86.00 | 86.00 |
| n400_r4_k3 | balanced_accuracy | 77.69 | 74.52 | 76.61 | 76.98 | 76.98 |
| n400_r9_k2 | accuracy | 94.00 | 87.80 | 94.60 | 94.00 | 94.80 |
| n400_r9_k2 | balanced_accuracy | 86.68 | 85.58 | 87.68 | 86.68 | 87.93 |
| n400_r9_k3 | accuracy | 84.80 | 82.20 | 88.20 | 84.00 | 88.00 |
| n400_r9_k3 | balanced_accuracy | 65.56 | 65.37 | 69.84 | 61.71 | 68.65 |
| n1200_r1_k2 | accuracy | 91.47 | 91.47 | 90.67 | 91.47 | 94.47 |
| n1200_r1_k2 | balanced_accuracy | 91.47 | 91.47 | 90.67 | 91.47 | 94.47 |
| n1200_r1_k3 | accuracy | 83.60 | 83.60 | 85.60 | 83.60 | 90.20 |
| n1200_r1_k3 | balanced_accuracy | 83.59 | 83.59 | 85.60 | 83.59 | 90.20 |
| n1200_r4_k2 | accuracy | 90.93 | 93.93 | 89.67 | 94.73 | 94.33 |
| n1200_r4_k2 | balanced_accuracy | 80.30 | 90.79 | 80.74 | 89.17 | 90.00 |
| n1200_r4_k3 | accuracy | 85.47 | 90.00 | 87.80 | 89.93 | 92.67 |
| n1200_r4_k3 | balanced_accuracy | 74.60 | 87.04 | 79.71 | 82.88 | 87.42 |
| n1200_r9_k2 | accuracy | 91.87 | 93.27 | 91.53 | 94.20 | 94.27 |
| n1200_r9_k2 | balanced_accuracy | 64.83 | 81.67 | 71.41 | 75.44 | 78.67 |
| n1200_r9_k3 | accuracy | 87.80 | 91.47 | 89.13 | 92.33 | 93.53 |
| n1200_r9_k3 | balanced_accuracy | 59.25 | 82.90 | 65.80 | 76.25 | 81.33 |

## Critérios pré-registados (média sobre configurações; unidade = configuração)

- O1, razão ≥ 4:1 (8 configurações): Δaccuracy vs factory_balanced = +2.12 pp (> 0 exigido); ΔBA vs factory = +4.99 pp (≥ 0 exigido) ⇒ **PASSA**
  - por configuração Δacc: n400_r4_k2 +0.00, n400_r4_k3 +6.40, n400_r9_k2 +6.20, n400_r9_k3 +1.80, n1200_r4_k2 +0.80, n1200_r4_k3 -0.07, n1200_r9_k2 +0.93, n1200_r9_k3 +0.87
  - por configuração ΔBA vs factory: n400_r4_k2 -0.24, n400_r4_k3 -0.70, n400_r9_k2 +0.00, n400_r9_k3 -3.85, n1200_r4_k2 +8.87, n1200_r4_k3 +8.28, n1200_r9_k2 +10.60, n1200_r9_k3 +17.00
- O2: Δaccuracy vs optimized, n = 1200 (6 configurações) = +4.18 pp (> 0 exigido); restantes (6) = +0.23 pp (≥ 0 exigido) ⇒ **PASSA**
  - por configuração: n1200_r1_k2 +3.80, n1200_r1_k3 +4.60, n1200_r4_k2 +4.67, n1200_r4_k3 +4.87, n1200_r9_k2 +2.73, n1200_r9_k3 +4.40, n400_r1_k2 -0.20, n400_r1_k3 +1.20, n400_r4_k2 +0.20, n400_r4_k3 +0.20, n400_r9_k2 +0.20, n400_r9_k3 -0.20

- Controlo: com razão 1:1 o O1 coincide com o factory em todas as unidades: True

## Secundária — modelos completos (seed 101, observed_only; não é critério de aceitação)

| configuração | Oracle | MLP acc | AS-TREPAN acc | TO acc | C4.5 acc | AS-TREPAN fid | TO fid | C4.5 fid | ordem acc AS>TO>C4.5 | fid AS>TO, AS>C4.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| n400_r1_k2 | factory | 87.0 | 74.0 | 69.0 | 72.0 | 77.0 | 72.0 | 79.0 | não | não |
| n400_r1_k2 | factory_balanced | 87.0 | 74.0 | 69.0 | 72.0 | 77.0 | 72.0 | 79.0 | não | não |
| n400_r1_k2 | optimized | 90.0 | 61.0 | 62.0 | 72.0 | 67.0 | 68.0 | 78.0 | não | não |
| n400_r1_k2 | factory_balanced_calibrated | 87.0 | 74.0 | 69.0 | 72.0 | 77.0 | 72.0 | 79.0 | não | não |
| n400_r1_k2 | optimized_acc | 92.0 | 75.0 | 73.0 | 72.0 | 83.0 | 79.0 | 76.0 | sim | sim |
| n400_r1_k3 | factory | 81.0 | 59.0 | 56.0 | 70.0 | 69.0 | 63.0 | 65.0 | não | sim |
| n400_r1_k3 | factory_balanced | 81.0 | 59.0 | 56.0 | 70.0 | 69.0 | 63.0 | 65.0 | não | sim |
| n400_r1_k3 | optimized | 73.0 | 60.0 | 66.0 | 70.0 | 63.0 | 63.0 | 65.0 | não | não |
| n400_r1_k3 | factory_balanced_calibrated | 81.0 | 59.0 | 56.0 | 70.0 | 69.0 | 63.0 | 65.0 | não | sim |
| n400_r1_k3 | optimized_acc | 76.0 | 63.0 | 70.0 | 70.0 | 73.0 | 74.0 | 63.0 | não | não |
| n400_r4_k2 | factory | 91.0 | 80.0 | 88.0 | 87.0 | 81.0 | 83.0 | 88.0 | não | não |
| n400_r4_k2 | factory_balanced | 93.0 | 81.0 | 81.0 | 87.0 | 84.0 | 84.0 | 90.0 | não | não |
| n400_r4_k2 | optimized | 97.0 | 88.0 | 88.0 | 87.0 | 91.0 | 87.0 | 90.0 | não | sim |
| n400_r4_k2 | factory_balanced_calibrated | 93.0 | 85.0 | 76.0 | 87.0 | 88.0 | 77.0 | 90.0 | não | não |
| n400_r4_k2 | optimized_acc | 94.0 | 84.0 | 89.0 | 87.0 | 86.0 | 91.0 | 91.0 | não | não |
| n400_r4_k3 | factory | 81.0 | 72.0 | 68.0 | 68.0 | 70.0 | 71.0 | 70.0 | não | não |
| n400_r4_k3 | factory_balanced | 79.0 | 76.0 | 68.0 | 68.0 | 73.0 | 65.0 | 71.0 | não | sim |
| n400_r4_k3 | optimized | 83.0 | 72.0 | 75.0 | 68.0 | 76.0 | 76.0 | 70.0 | não | não |
| n400_r4_k3 | factory_balanced_calibrated | 82.0 | 74.0 | 75.0 | 68.0 | 73.0 | 71.0 | 69.0 | não | sim |
| n400_r4_k3 | optimized_acc | 86.0 | 69.0 | 62.0 | 68.0 | 78.0 | 68.0 | 73.0 | não | sim |
| n400_r9_k2 | factory | 95.0 | 88.0 | 88.0 | 89.0 | 87.0 | 87.0 | 88.0 | não | não |
| n400_r9_k2 | factory_balanced | 94.0 | 90.0 | 88.0 | 89.0 | 90.0 | 84.0 | 85.0 | não | sim |
| n400_r9_k2 | optimized | 96.0 | 91.0 | 91.0 | 89.0 | 89.0 | 91.0 | 87.0 | não | não |
| n400_r9_k2 | factory_balanced_calibrated | 94.0 | 92.0 | 90.0 | 89.0 | 92.0 | 90.0 | 89.0 | sim | sim |
| n400_r9_k2 | optimized_acc | 96.0 | 95.0 | 93.0 | 89.0 | 95.0 | 95.0 | 91.0 | sim | não |
| n400_r9_k3 | factory | 86.0 | 82.0 | 81.0 | 72.0 | 83.0 | 82.0 | 75.0 | sim | sim |
| n400_r9_k3 | factory_balanced | 77.0 | 83.0 | 77.0 | 72.0 | 75.0 | 74.0 | 74.0 | sim | sim |
| n400_r9_k3 | optimized | 84.0 | 86.0 | 82.0 | 72.0 | 81.0 | 79.0 | 76.0 | sim | sim |
| n400_r9_k3 | factory_balanced_calibrated | 88.0 | 84.0 | 84.0 | 72.0 | 80.0 | 82.0 | 76.0 | não | não |
| n400_r9_k3 | optimized_acc | 88.0 | 85.0 | 86.0 | 72.0 | 85.0 | 89.0 | 77.0 | não | não |
| n1200_r1_k2 | factory | 87.3 | 74.7 | 78.3 | 83.3 | 78.0 | 80.3 | 81.3 | não | não |
| n1200_r1_k2 | factory_balanced | 87.3 | 74.7 | 78.3 | 83.3 | 78.0 | 80.3 | 81.3 | não | não |
| n1200_r1_k2 | optimized | 90.3 | 77.3 | 79.3 | 83.3 | 79.7 | 79.7 | 81.7 | não | não |
| n1200_r1_k2 | factory_balanced_calibrated | 87.3 | 74.7 | 78.3 | 83.3 | 78.0 | 80.3 | 81.3 | não | não |
| n1200_r1_k2 | optimized_acc | 92.0 | 80.0 | 76.7 | 83.3 | 78.7 | 76.7 | 82.0 | não | não |
| n1200_r1_k3 | factory | 79.7 | 70.0 | 74.0 | 68.3 | 70.7 | 73.3 | 67.0 | não | não |
| n1200_r1_k3 | factory_balanced | 79.7 | 70.0 | 74.0 | 68.3 | 70.7 | 73.3 | 67.0 | não | não |
| n1200_r1_k3 | optimized | 84.7 | 71.3 | 71.7 | 68.3 | 72.3 | 72.0 | 68.7 | não | sim |
| n1200_r1_k3 | factory_balanced_calibrated | 79.7 | 70.0 | 74.0 | 68.3 | 70.7 | 73.3 | 67.0 | não | não |
| n1200_r1_k3 | optimized_acc | 89.3 | 73.0 | 71.0 | 68.3 | 74.3 | 76.0 | 67.7 | sim | não |
| n1200_r4_k2 | factory | 92.7 | 88.7 | 88.0 | 83.3 | 93.3 | 92.7 | 88.7 | sim | sim |
| n1200_r4_k2 | factory_balanced | 90.7 | 83.0 | 87.3 | 83.3 | 84.3 | 88.0 | 88.0 | não | não |
| n1200_r4_k2 | optimized | 85.0 | 83.0 | 83.0 | 83.3 | 83.3 | 82.0 | 79.0 | não | sim |
| n1200_r4_k2 | factory_balanced_calibrated | 94.0 | 86.3 | 82.3 | 83.3 | 91.0 | 86.3 | 87.3 | não | sim |
| n1200_r4_k2 | optimized_acc | 91.3 | 84.0 | 84.7 | 83.3 | 87.3 | 88.0 | 86.0 | não | não |
| n1200_r4_k3 | factory | 91.3 | 80.0 | 81.3 | 78.3 | 82.3 | 83.3 | 80.7 | não | não |
| n1200_r4_k3 | factory_balanced | 92.0 | 76.7 | 77.7 | 78.3 | 80.0 | 77.3 | 79.3 | não | sim |
| n1200_r4_k3 | optimized | 89.7 | 80.0 | 83.0 | 78.3 | 83.7 | 83.7 | 77.7 | não | não |
| n1200_r4_k3 | factory_balanced_calibrated | 91.7 | 84.0 | 81.3 | 78.3 | 83.0 | 82.3 | 81.0 | sim | sim |
| n1200_r4_k3 | optimized_acc | 93.7 | 69.7 | 79.0 | 78.3 | 73.0 | 81.0 | 79.3 | não | não |
| n1200_r9_k2 | factory | 92.0 | 90.7 | 88.3 | 85.3 | 95.3 | 93.7 | 88.0 | sim | sim |
| n1200_r9_k2 | factory_balanced | 91.7 | 88.3 | 90.7 | 85.3 | 90.7 | 93.0 | 86.3 | não | não |
| n1200_r9_k2 | optimized | 83.0 | 85.3 | 85.3 | 85.3 | 83.7 | 80.3 | 79.0 | não | sim |
| n1200_r9_k2 | factory_balanced_calibrated | 92.0 | 89.3 | 90.0 | 85.3 | 94.7 | 94.0 | 87.3 | não | sim |
| n1200_r9_k2 | optimized_acc | 91.0 | 88.0 | 88.7 | 85.3 | 90.3 | 93.0 | 87.7 | não | não |
| n1200_r9_k3 | factory | 85.3 | 83.0 | 82.3 | 83.3 | 95.0 | 94.0 | 85.0 | não | sim |
| n1200_r9_k3 | factory_balanced | 90.7 | 83.7 | 83.3 | 83.3 | 83.3 | 82.0 | 83.0 | não | sim |
| n1200_r9_k3 | optimized | 86.7 | 81.7 | 82.0 | 83.3 | 89.0 | 90.3 | 84.7 | não | não |
| n1200_r9_k3 | factory_balanced_calibrated | 91.3 | 86.0 | 86.0 | 83.3 | 89.3 | 91.0 | 85.7 | não | não |
| n1200_r9_k3 | optimized_acc | 92.3 | 85.0 | 84.7 | 83.3 | 86.0 | 86.0 | 83.7 | sim | não |
