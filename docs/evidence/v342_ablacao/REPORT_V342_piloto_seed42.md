# Ablação v3.4 — tabelas reconstruídas dos brutos

Unidades: 2 (breast_cancer, digits); estado `observed_only` (DEV).

## Médias por dataset e braço (accuracy principal; `ll_*` = árvore podada pelo MDL nos braços com folhas lineares)

| dataset | arm | accuracy_real_labels | fidelity_to_oracle | balanced_accuracy_real_labels | macro_f1_real_labels | node_count | depth | ll_node_count | ll_depth | ll_linear_leaves | ll_linear_params | ll_linear_blocked_by_support | ll_constant_prunes_blocked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | AS-TREPAN | 0.9301 | 0.9021 | 0.9328 | 0.9261 | 27.0000 | 7.0000 | 15.0000 | 5.0000 | 7.0000 | 19.0000 | 0.0000 | 0.0000 |
| breast_cancer | C4.5 | 0.9371 | 0.9371 | 0.9267 | 0.9317 | 17.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | MLP | 0.9580 |  | 0.9628 | 0.9557 |  |  |  |  |  |  |  |  |
| breast_cancer | O_soft | 0.9441 | 0.9441 | 0.9400 | 0.9400 | 23.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | O_soft+LL | 0.9510 | 0.9510 | 0.9456 | 0.9473 | 23.0000 | 6.0000 | 21.0000 | 6.0000 | 10.0000 | 30.0000 | 0.0000 | 0.0000 |
| breast_cancer | R | 0.9441 | 0.9441 | 0.9400 | 0.9400 | 23.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | R+cm | 0.9441 | 0.9441 | 0.9400 | 0.9400 | 23.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | R+cm perm | 0.9441 | 0.9441 | 0.9400 | 0.9400 | 23.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | R+cm rand | 0.9441 | 0.9441 | 0.9400 | 0.9400 | 23.0000 | 6.0000 |  |  |  |  |  |  |
| breast_cancer | R_v2 | 0.9510 | 0.9371 | 0.9572 | 0.9485 | 31.0000 | 11.0000 |  |  |  |  |  |  |
| breast_cancer | Original | 0.9371 | 0.9371 | 0.9345 | 0.9328 | 27.0000 | 6.0000 |  |  |  |  |  |  |
| digits | AS-TREPAN | 0.8578 | 0.8489 | 0.8566 | 0.8561 | 249.0000 | 14.0000 | 247.0000 | 14.0000 | 2.0000 | 15.0000 | 162.0000 | 16.0000 |
| digits | C4.5 | 0.8267 | 0.8289 | 0.8259 | 0.8263 | 163.0000 | 15.0000 |  |  |  |  |  |  |
| digits | MLP | 0.9600 |  | 0.9596 | 0.9598 |  |  |  |  |  |  |  |  |
| digits | O_soft | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 |  |  |  |  |  |  |
| digits | O_soft+LL | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 | 241.0000 | 12.0000 | 1.0000 | 6.0000 | 156.0000 | 14.0000 |
| digits | R | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 |  |  |  |  |  |  |
| digits | R+cm | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 |  |  |  |  |  |  |
| digits | R+cm perm | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 |  |  |  |  |  |  |
| digits | R+cm rand | 0.8222 | 0.8244 | 0.8212 | 0.8210 | 241.0000 | 12.0000 |  |  |  |  |  |  |
| digits | R_v2 | 0.8333 | 0.8178 | 0.8334 | 0.8338 | 235.0000 | 12.0000 |  |  |  |  |  |  |
| digits | Original | 0.8178 | 0.8156 | 0.8170 | 0.8154 | 243.0000 | 12.0000 |  |  |  |  |  |  |

## Contrastes emparelhados (média por dataset; média entre datasets)

| contraste | métrica | breast_cancer | digits | média_datasets |
|---|---|---|---|---|
| O_soft − Original | acc | 0.0070 | 0.0044 | 0.0057 |
| O_soft − Original | fid | 0.0070 | 0.0089 | 0.0079 |
| O_soft − Original | BA | 0.0056 | 0.0042 | 0.0049 |
| O_soft − Original | F1m | 0.0072 | 0.0056 | 0.0064 |
| O_soft − Original | nós | -4.0000 | -2.0000 | -3.0000 |
| O_soft − Original | prof | 0.0000 | 0.0000 | 0.0000 |
| O_soft+LL − O_soft | acc | 0.0070 | 0.0000 | 0.0035 |
| O_soft+LL − O_soft | fid | 0.0070 | 0.0000 | 0.0035 |
| O_soft+LL − O_soft | BA | 0.0056 | 0.0000 | 0.0028 |
| O_soft+LL − O_soft | F1m | 0.0073 | 0.0000 | 0.0036 |
| O_soft+LL − O_soft | nós | 0.0000 | 0.0000 | 0.0000 |
| O_soft+LL − O_soft | prof | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | acc | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | fid | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | BA | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | F1m | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | nós | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | prof | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | acc | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | fid | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | BA | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | F1m | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | nós | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | prof | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | acc | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | fid | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | BA | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | F1m | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | nós | 0.0000 | 0.0000 | 0.0000 |
| R+cm − R | prof | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | acc | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | fid | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | BA | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | F1m | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | nós | 0.0000 | 0.0000 | 0.0000 |
| R+cm − perm | prof | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | acc | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | fid | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | BA | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | F1m | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | nós | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | prof | 0.0000 | 0.0000 | 0.0000 |
| AS-TREPAN − O_soft+LL | acc | -0.0210 | 0.0356 | 0.0073 |
| AS-TREPAN − O_soft+LL | fid | -0.0490 | 0.0244 | -0.0123 |
| AS-TREPAN − O_soft+LL | BA | -0.0128 | 0.0355 | 0.0113 |
| AS-TREPAN − O_soft+LL | F1m | -0.0212 | 0.0351 | 0.0069 |
| AS-TREPAN − O_soft+LL | nós | 4.0000 | 8.0000 | 6.0000 |
| AS-TREPAN − O_soft+LL | prof | 1.0000 | 2.0000 | 1.5000 |
| AS-TREPAN − Original | acc | -0.0070 | 0.0400 | 0.0165 |
| AS-TREPAN − Original | fid | -0.0350 | 0.0333 | -0.0008 |
| AS-TREPAN − Original | BA | -0.0017 | 0.0397 | 0.0190 |
| AS-TREPAN − Original | F1m | -0.0067 | 0.0406 | 0.0170 |
| AS-TREPAN − Original | nós | 0.0000 | 6.0000 | 3.0000 |
| AS-TREPAN − Original | prof | 1.0000 | 2.0000 | 1.5000 |
| Original − C4.5 | acc | 0.0000 | -0.0089 | -0.0044 |
| Original − C4.5 | fid | 0.0000 | -0.0133 | -0.0067 |
| Original − C4.5 | BA | 0.0078 | -0.0089 | -0.0006 |
| Original − C4.5 | F1m | 0.0011 | -0.0109 | -0.0049 |
| Original − C4.5 | nós | 10.0000 | 80.0000 | 45.0000 |
| Original − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| R_v2 − C4.5 | acc | 0.0140 | 0.0067 | 0.0103 |
| R_v2 − C4.5 | fid | 0.0000 | -0.0111 | -0.0056 |
| R_v2 − C4.5 | BA | 0.0305 | 0.0075 | 0.0190 |
| R_v2 − C4.5 | F1m | 0.0167 | 0.0075 | 0.0121 |
| R_v2 − C4.5 | nós | 14.0000 | 72.0000 | 43.0000 |
| R_v2 − C4.5 | prof | 5.0000 | -3.0000 | 1.0000 |
| O_soft − C4.5 | acc | 0.0070 | -0.0044 | 0.0013 |
| O_soft − C4.5 | fid | 0.0070 | -0.0044 | 0.0013 |
| O_soft − C4.5 | BA | 0.0133 | -0.0047 | 0.0043 |
| O_soft − C4.5 | F1m | 0.0083 | -0.0053 | 0.0015 |
| O_soft − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| O_soft − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| O_soft+LL − C4.5 | acc | 0.0140 | -0.0044 | 0.0048 |
| O_soft+LL − C4.5 | fid | 0.0140 | -0.0044 | 0.0048 |
| O_soft+LL − C4.5 | BA | 0.0189 | -0.0047 | 0.0071 |
| O_soft+LL − C4.5 | F1m | 0.0156 | -0.0053 | 0.0052 |
| O_soft+LL − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| O_soft+LL − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| R − C4.5 | acc | 0.0070 | -0.0044 | 0.0013 |
| R − C4.5 | fid | 0.0070 | -0.0044 | 0.0013 |
| R − C4.5 | BA | 0.0133 | -0.0047 | 0.0043 |
| R − C4.5 | F1m | 0.0083 | -0.0053 | 0.0015 |
| R − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| R − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| R+cm − C4.5 | acc | 0.0070 | -0.0044 | 0.0013 |
| R+cm − C4.5 | fid | 0.0070 | -0.0044 | 0.0013 |
| R+cm − C4.5 | BA | 0.0133 | -0.0047 | 0.0043 |
| R+cm − C4.5 | F1m | 0.0083 | -0.0053 | 0.0015 |
| R+cm − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| R+cm − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| R+cm perm − C4.5 | acc | 0.0070 | -0.0044 | 0.0013 |
| R+cm perm − C4.5 | fid | 0.0070 | -0.0044 | 0.0013 |
| R+cm perm − C4.5 | BA | 0.0133 | -0.0047 | 0.0043 |
| R+cm perm − C4.5 | F1m | 0.0083 | -0.0053 | 0.0015 |
| R+cm perm − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| R+cm perm − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| R+cm rand − C4.5 | acc | 0.0070 | -0.0044 | 0.0013 |
| R+cm rand − C4.5 | fid | 0.0070 | -0.0044 | 0.0013 |
| R+cm rand − C4.5 | BA | 0.0133 | -0.0047 | 0.0043 |
| R+cm rand − C4.5 | F1m | 0.0083 | -0.0053 | 0.0015 |
| R+cm rand − C4.5 | nós | 6.0000 | 78.0000 | 42.0000 |
| R+cm rand − C4.5 | prof | 0.0000 | -3.0000 | -1.5000 |
| AS-TREPAN − C4.5 | acc | -0.0070 | 0.0311 | 0.0121 |
| AS-TREPAN − C4.5 | fid | -0.0350 | 0.0200 | -0.0075 |
| AS-TREPAN − C4.5 | BA | 0.0061 | 0.0308 | 0.0184 |
| AS-TREPAN − C4.5 | F1m | -0.0056 | 0.0298 | 0.0121 |
| AS-TREPAN − C4.5 | nós | 10.0000 | 86.0000 | 48.0000 |
| AS-TREPAN − C4.5 | prof | 1.0000 | -1.0000 | 0.0000 |

## Elegibilidade z(O, D) e decisões da porta D1

| arm | fallback_gate | fallback_ineligible | reloaded |
|---|---|---|---|
| as_trepan | 0 | 0 | 2 |
| r | 2 | 0 | 0 |
| r_cm | 2 | 0 | 0 |
| r_cm_perm | 0 | 2 | 0 |
| r_cm_rand | 2 | 0 | 0 |

| dataset | seed | arm | z | eligible | decision | gate_mean_delta_acc | gate_mean_delta_fid | gate_lcb | gate_queries |
|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | 42 | as_trepan | 3.4220 | True | reloaded | 0.0000 | 0.0596 | 0.0323 | 312132.0000 |
| breast_cancer | 42 | r | 3.4220 | True | fallback_gate | -0.0024 | -0.0135 | -0.0822 | 158233.0000 |
| breast_cancer | 42 | r_cm | 3.4220 | True | fallback_gate | 0.0094 | 0.0062 | -0.0241 | 158603.0000 |
| breast_cancer | 42 | r_cm_perm | -0.7084 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 42 | r_cm_rand | 3.4220 | True | fallback_gate | 0.0117 | -0.0107 | -0.0626 | 158712.0000 |
| digits | 42 | as_trepan | 6.9371 | True | reloaded | 0.0067 | 0.0222 | 0.0009 | 3245989.0000 |
| digits | 42 | r | 6.9371 | True | fallback_gate | -0.0059 | 0.0025 | -0.0306 | 1662199.0000 |
| digits | 42 | r_cm | 6.9371 | True | fallback_gate | 0.0045 | 0.0217 | -0.0011 | 1655997.0000 |
| digits | 42 | r_cm_perm | -0.9546 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 42 | r_cm_rand | 6.9371 | True | fallback_gate | 0.0082 | 0.0116 | -0.0244 | 1666900.0000 |

## Auditoria dos m-of-n conceituais (somas por dataset e braço; só o ajuste final, as dobras da porta não entram)

| dataset | arm | nodes | groups_tested | groups_accepted | candidates | winners | siblings_tested | active_siblings | literals_missing | families_lt2_literals |
|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | as_trepan | 15 | 45 | 42 | 163 | 9 | 495 | 339 | 0 | 0 |
| digits | as_trepan | 127 | 381 | 335 | 993 | 38 | 8509 | 4200 | 0 | 0 |

## Hierarquia conjunta por unidade

| dataset | seed | nivel1_R+cm_vs_O_soft | nivel2_R+cm | nivel1_AS-TREPAN_vs_O_soft+LL | nivel2_AS-TREPAN |
|---|---|---|---|---|---|
| breast_cancer | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |

Contagens nivel1_R+cm_vs_O_soft: {"EQUIVALENT": 2}

Contagens nivel2_R+cm: {"HIERARCHY_INFEASIBLE": 2}

Contagens nivel1_AS-TREPAN_vs_O_soft+LL: {"NO_GAIN": 1, "ONTOLOGICAL_JOINT_GAIN": 1}

Contagens nivel2_AS-TREPAN: {"HIERARCHY_INFEASIBLE": 2}

## Leitura pré-registada

- v3.4-a ganho ontológico observado (R+cm > O_soft, > perm e > rand em acc E fid) = NÃO (vs O_soft Δacc=+0.0000, Δfid=+0.0000; vs perm Δacc=+0.0000, Δfid=+0.0000; vs rand Δacc=+0.0000, Δfid=+0.0000)
- Efeito isolado do m-of-n conceitual (R+cm − R): Δacc=+0.0000, Δfid=+0.0000
- v3.4-b folhas lineares MDL úteis (O_soft+LL − O_soft) = SIM (Δacc=+0.0035, Δfid=+0.0035)
- AS-TREPAN vs O_soft+LL (parte ontológica) = TRADEOFF (Δacc=+0.0073, Δfid=-0.0123); vs Original canónico Δacc=+0.0165, Δfid=-0.0008
- Segurança da porta D1 (R ≥ O_soft) = SIM (Δacc=+0.0000, Δfid=+0.0000)
- Estado: observed_only (DEV; unidade de inferência = dataset).
