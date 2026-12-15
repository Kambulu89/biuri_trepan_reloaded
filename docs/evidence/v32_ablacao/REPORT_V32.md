# Ablação v3.2 — tabelas reconstruídas dos brutos

Unidades: 20 (breast_cancer, digits, iris, wine); estado `observed_only` (DEV).

## Médias por dataset e braço (accuracy principal; BA, macro-F1, nós e profundidade ao lado)

| dataset | arm | accuracy_real_labels | fidelity_to_oracle | balanced_accuracy_real_labels | macro_f1_real_labels | node_count | depth |
|---|---|---|---|---|---|---|---|
| breast_cancer | C4.5 | 0.9301 | 0.9231 | 0.9212 | 0.9243 | 17.0000 | 5.6000 |
| breast_cancer | O_soft | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |
| breast_cancer | O_soft+bnd | 0.9441 | 0.9343 | 0.9362 | 0.9395 | 33.8000 | 8.0000 |
| breast_cancer | R | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |
| breast_cancer | R+bnd | 0.9441 | 0.9343 | 0.9362 | 0.9395 | 33.8000 | 8.0000 |
| breast_cancer | R+bnd+grp | 0.9427 | 0.9329 | 0.9366 | 0.9384 | 33.4000 | 7.0000 |
| breast_cancer | R+bnd+grp perm | 0.9441 | 0.9343 | 0.9362 | 0.9395 | 33.8000 | 8.0000 |
| breast_cancer | R+bnd+grp rand | 0.9413 | 0.9315 | 0.9355 | 0.9369 | 34.2000 | 7.8000 |
| breast_cancer | R_v2 | 0.9357 | 0.9259 | 0.9318 | 0.9310 | 30.6000 | 7.8000 |
| breast_cancer | Original | 0.9329 | 0.9371 | 0.9296 | 0.9282 | 32.2000 | 7.0000 |
| digits | C4.5 | 0.8529 | 0.8431 | 0.8524 | 0.8527 | 169.4000 | 15.2000 |
| digits | O_soft | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |
| digits | O_soft+bnd | 0.8529 | 0.8489 | 0.8520 | 0.8512 | 242.6000 | 14.0000 |
| digits | R | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |
| digits | R+bnd | 0.8529 | 0.8489 | 0.8520 | 0.8512 | 242.6000 | 14.0000 |
| digits | R+bnd+grp | 0.8529 | 0.8489 | 0.8520 | 0.8512 | 242.6000 | 14.0000 |
| digits | R+bnd+grp perm | 0.8529 | 0.8489 | 0.8520 | 0.8512 | 242.6000 | 14.0000 |
| digits | R+bnd+grp rand | 0.8529 | 0.8489 | 0.8520 | 0.8512 | 242.6000 | 14.0000 |
| digits | R_v2 | 0.8236 | 0.8227 | 0.8228 | 0.8222 | 235.4000 | 12.2000 |
| digits | Original | 0.8227 | 0.8227 | 0.8217 | 0.8206 | 231.8000 | 12.4000 |
| iris | C4.5 | 0.9579 | 0.9684 | 0.9581 | 0.9580 | 8.6000 | 3.8000 |
| iris | O_soft | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |
| iris | O_soft+bnd | 0.9211 | 0.9737 | 0.9214 | 0.9222 | 42.6000 | 10.0000 |
| iris | R | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |
| iris | R+bnd | 0.9211 | 0.9737 | 0.9214 | 0.9222 | 42.6000 | 10.0000 |
| iris | R+bnd+grp | 0.9211 | 0.9737 | 0.9214 | 0.9222 | 42.6000 | 10.0000 |
| iris | R+bnd+grp perm | 0.9211 | 0.9737 | 0.9214 | 0.9222 | 42.6000 | 10.0000 |
| iris | R+bnd+grp rand | 0.9211 | 0.9737 | 0.9214 | 0.9222 | 42.6000 | 10.0000 |
| iris | R_v2 | 0.9526 | 0.9526 | 0.9530 | 0.9529 | 40.6000 | 9.8000 |
| iris | Original | 0.9316 | 0.9632 | 0.9321 | 0.9319 | 42.2000 | 10.2000 |
| wine | C4.5 | 0.9289 | 0.9156 | 0.9319 | 0.9287 | 9.8000 | 3.6000 |
| wine | O_soft | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |
| wine | O_soft+bnd | 0.9422 | 0.9200 | 0.9411 | 0.9441 | 40.2000 | 8.6000 |
| wine | R | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |
| wine | R+bnd | 0.9422 | 0.9200 | 0.9411 | 0.9441 | 40.2000 | 8.6000 |
| wine | R+bnd+grp | 0.9422 | 0.9200 | 0.9411 | 0.9441 | 40.2000 | 8.6000 |
| wine | R+bnd+grp perm | 0.9422 | 0.9200 | 0.9411 | 0.9441 | 40.2000 | 8.6000 |
| wine | R+bnd+grp rand | 0.9378 | 0.9156 | 0.9381 | 0.9400 | 41.8000 | 8.4000 |
| wine | R_v2 | 0.9022 | 0.8889 | 0.9011 | 0.9037 | 41.0000 | 9.6000 |
| wine | Original | 0.9289 | 0.9200 | 0.9274 | 0.9286 | 38.2000 | 9.2000 |

## Contrastes emparelhados (média por dataset; média entre datasets)

| contraste | métrica | breast_cancer | digits | iris | wine | média_datasets |
|---|---|---|---|---|---|---|
| O_soft − Original | acc | 0.0028 | 0.0156 | 0.0105 | 0.0178 | 0.0117 |
| O_soft − Original | fid | 0.0056 | 0.0133 | -0.0105 | 0.0133 | 0.0054 |
| O_soft − Original | BA | 0.0007 | 0.0160 | 0.0107 | 0.0222 | 0.0124 |
| O_soft − Original | F1m | 0.0027 | 0.0170 | 0.0099 | 0.0180 | 0.0119 |
| O_soft − Original | nós | -1.6000 | 5.6000 | -1.2000 | 3.2000 | 1.5000 |
| O_soft − Original | prof | 0.4000 | -0.2000 | -0.6000 | 0.0000 | -0.1000 |
| O_soft+bnd − O_soft | acc | 0.0084 | 0.0147 | -0.0211 | -0.0044 | -0.0006 |
| O_soft+bnd − O_soft | fid | -0.0084 | 0.0129 | 0.0211 | -0.0133 | 0.0031 |
| O_soft+bnd − O_soft | BA | 0.0059 | 0.0144 | -0.0214 | -0.0085 | -0.0024 |
| O_soft+bnd − O_soft | F1m | 0.0086 | 0.0136 | -0.0197 | -0.0025 | -0.0000 |
| O_soft+bnd − O_soft | nós | 3.2000 | 5.2000 | 1.6000 | -1.2000 | 2.2000 |
| O_soft+bnd − O_soft | prof | 0.6000 | 1.8000 | 0.4000 | -0.6000 | 0.5500 |
| R − O_soft | acc | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | fid | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | BA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | F1m | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | nós | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | prof | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | acc | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | fid | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | BA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | F1m | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | nós | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd − O_soft+bnd | prof | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+bnd+grp − O_soft+bnd | acc | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − O_soft+bnd | fid | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − O_soft+bnd | BA | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0001 |
| R+bnd+grp − O_soft+bnd | F1m | -0.0012 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − O_soft+bnd | nós | -0.4000 | 0.0000 | 0.0000 | 0.0000 | -0.1000 |
| R+bnd+grp − O_soft+bnd | prof | -1.0000 | 0.0000 | 0.0000 | 0.0000 | -0.2500 |
| R+bnd+grp − R+bnd | acc | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − R+bnd | fid | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − R+bnd | BA | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0001 |
| R+bnd+grp − R+bnd | F1m | -0.0012 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − R+bnd | nós | -0.4000 | 0.0000 | 0.0000 | 0.0000 | -0.1000 |
| R+bnd+grp − R+bnd | prof | -1.0000 | 0.0000 | 0.0000 | 0.0000 | -0.2500 |
| R+bnd+grp − perm | acc | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − perm | fid | -0.0014 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − perm | BA | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0001 |
| R+bnd+grp − perm | F1m | -0.0012 | 0.0000 | 0.0000 | 0.0000 | -0.0003 |
| R+bnd+grp − perm | nós | -0.4000 | 0.0000 | 0.0000 | 0.0000 | -0.1000 |
| R+bnd+grp − perm | prof | -1.0000 | 0.0000 | 0.0000 | 0.0000 | -0.2500 |
| R+bnd+grp − rand | acc | 0.0014 | 0.0000 | 0.0000 | 0.0044 | 0.0015 |
| R+bnd+grp − rand | fid | 0.0014 | 0.0000 | 0.0000 | 0.0044 | 0.0015 |
| R+bnd+grp − rand | BA | 0.0011 | 0.0000 | 0.0000 | 0.0030 | 0.0010 |
| R+bnd+grp − rand | F1m | 0.0014 | 0.0000 | 0.0000 | 0.0041 | 0.0014 |
| R+bnd+grp − rand | nós | -0.8000 | 0.0000 | 0.0000 | -1.6000 | -0.6000 |
| R+bnd+grp − rand | prof | -0.8000 | 0.0000 | 0.0000 | 0.2000 | -0.1500 |
| Original − C4.5 | acc | 0.0028 | -0.0302 | -0.0263 | -0.0000 | -0.0134 |
| Original − C4.5 | fid | 0.0140 | -0.0204 | -0.0053 | 0.0044 | -0.0018 |
| Original − C4.5 | BA | 0.0084 | -0.0307 | -0.0261 | -0.0044 | -0.0132 |
| Original − C4.5 | F1m | 0.0039 | -0.0321 | -0.0261 | -0.0001 | -0.0136 |
| Original − C4.5 | nós | 15.2000 | 62.4000 | 33.6000 | 28.4000 | 34.9000 |
| Original − C4.5 | prof | 1.4000 | -2.8000 | 6.4000 | 5.6000 | 2.6500 |
| O_soft − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| O_soft − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| O_soft − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| O_soft − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| O_soft − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| O_soft − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| O_soft+bnd − C4.5 | acc | 0.0140 | 0.0000 | -0.0368 | 0.0133 | -0.0024 |
| O_soft+bnd − C4.5 | fid | 0.0112 | 0.0058 | 0.0053 | 0.0044 | 0.0067 |
| O_soft+bnd − C4.5 | BA | 0.0150 | -0.0003 | -0.0368 | 0.0093 | -0.0032 |
| O_soft+bnd − C4.5 | F1m | 0.0152 | -0.0015 | -0.0359 | 0.0153 | -0.0017 |
| O_soft+bnd − C4.5 | nós | 16.8000 | 73.2000 | 34.0000 | 30.4000 | 38.6000 |
| O_soft+bnd − C4.5 | prof | 2.4000 | -1.2000 | 6.2000 | 5.0000 | 3.1000 |
| R_v2 − C4.5 | acc | 0.0056 | -0.0293 | -0.0053 | -0.0267 | -0.0139 |
| R_v2 − C4.5 | fid | 0.0028 | -0.0204 | -0.0158 | -0.0267 | -0.0150 |
| R_v2 − C4.5 | BA | 0.0106 | -0.0296 | -0.0051 | -0.0307 | -0.0137 |
| R_v2 − C4.5 | F1m | 0.0067 | -0.0305 | -0.0051 | -0.0250 | -0.0135 |
| R_v2 − C4.5 | nós | 13.6000 | 66.0000 | 32.0000 | 31.2000 | 35.7000 |
| R_v2 − C4.5 | prof | 2.2000 | -3.0000 | 6.0000 | 6.0000 | 2.8000 |
| R − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| R − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| R − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| R − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| R − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| R − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| R+bnd − C4.5 | acc | 0.0140 | 0.0000 | -0.0368 | 0.0133 | -0.0024 |
| R+bnd − C4.5 | fid | 0.0112 | 0.0058 | 0.0053 | 0.0044 | 0.0067 |
| R+bnd − C4.5 | BA | 0.0150 | -0.0003 | -0.0368 | 0.0093 | -0.0032 |
| R+bnd − C4.5 | F1m | 0.0152 | -0.0015 | -0.0359 | 0.0153 | -0.0017 |
| R+bnd − C4.5 | nós | 16.8000 | 73.2000 | 34.0000 | 30.4000 | 38.6000 |
| R+bnd − C4.5 | prof | 2.4000 | -1.2000 | 6.2000 | 5.0000 | 3.1000 |
| R+bnd+grp − C4.5 | acc | 0.0126 | 0.0000 | -0.0368 | 0.0133 | -0.0027 |
| R+bnd+grp − C4.5 | fid | 0.0098 | 0.0058 | 0.0053 | 0.0044 | 0.0063 |
| R+bnd+grp − C4.5 | BA | 0.0154 | -0.0003 | -0.0368 | 0.0093 | -0.0031 |
| R+bnd+grp − C4.5 | F1m | 0.0140 | -0.0015 | -0.0359 | 0.0153 | -0.0020 |
| R+bnd+grp − C4.5 | nós | 16.4000 | 73.2000 | 34.0000 | 30.4000 | 38.5000 |
| R+bnd+grp − C4.5 | prof | 1.4000 | -1.2000 | 6.2000 | 5.0000 | 2.8500 |
| R+bnd+grp perm − C4.5 | acc | 0.0140 | 0.0000 | -0.0368 | 0.0133 | -0.0024 |
| R+bnd+grp perm − C4.5 | fid | 0.0112 | 0.0058 | 0.0053 | 0.0044 | 0.0067 |
| R+bnd+grp perm − C4.5 | BA | 0.0150 | -0.0003 | -0.0368 | 0.0093 | -0.0032 |
| R+bnd+grp perm − C4.5 | F1m | 0.0152 | -0.0015 | -0.0359 | 0.0153 | -0.0017 |
| R+bnd+grp perm − C4.5 | nós | 16.8000 | 73.2000 | 34.0000 | 30.4000 | 38.6000 |
| R+bnd+grp perm − C4.5 | prof | 2.4000 | -1.2000 | 6.2000 | 5.0000 | 3.1000 |
| R+bnd+grp rand − C4.5 | acc | 0.0112 | 0.0000 | -0.0368 | 0.0089 | -0.0042 |
| R+bnd+grp rand − C4.5 | fid | 0.0084 | 0.0058 | 0.0053 | 0.0000 | 0.0049 |
| R+bnd+grp rand − C4.5 | BA | 0.0143 | -0.0003 | -0.0368 | 0.0063 | -0.0041 |
| R+bnd+grp rand − C4.5 | F1m | 0.0126 | -0.0015 | -0.0359 | 0.0113 | -0.0034 |
| R+bnd+grp rand − C4.5 | nós | 17.2000 | 73.2000 | 34.0000 | 32.0000 | 39.1000 |
| R+bnd+grp rand − C4.5 | prof | 2.2000 | -1.2000 | 6.2000 | 4.8000 | 3.0000 |

## Elegibilidade z(O, D) e decisões da porta

| arm | fallback_gate | fallback_ineligible | reloaded |
|---|---|---|---|
| r | 15 | 5 | 0 |
| r_bnd | 15 | 5 | 0 |
| r_bnd_grp | 14 | 5 | 1 |
| r_bnd_grp_perm | 1 | 19 | 0 |
| r_bnd_grp_rand | 13 | 5 | 2 |

| dataset | seed | arm | z | eligible | decision | gate_mean_delta_acc | gate_mean_delta_fid | gate_lcb | gate_queries |
|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | 7 | r | 3.3586 | True | fallback_gate | -0.0024 | -0.0024 | -0.0479 | 152645.0000 |
| breast_cancer | 7 | r_bnd | 3.3586 | True | fallback_gate | -0.0259 | -0.0259 | -0.0810 | 145709.0000 |
| breast_cancer | 7 | r_bnd_grp | 3.3586 | True | fallback_gate | -0.0141 | -0.0141 | -0.0712 | 144264.0000 |
| breast_cancer | 7 | r_bnd_grp_perm | -1.2083 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 7 | r_bnd_grp_rand | 3.3586 | True | fallback_gate | 0.0070 | 0.0070 | -0.0114 | 145118.0000 |
| breast_cancer | 11 | r | 2.9531 | True | fallback_gate | -0.0001 | -0.0001 | -0.0807 | 148880.0000 |
| breast_cancer | 11 | r_bnd | 2.9531 | True | fallback_gate | -0.0001 | -0.0001 | -0.0743 | 144152.0000 |
| breast_cancer | 11 | r_bnd_grp | 2.9531 | True | reloaded | 0.0211 | 0.0211 | 0.0092 | 143844.0000 |
| breast_cancer | 11 | r_bnd_grp_perm | -1.1959 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 11 | r_bnd_grp_rand | 2.9531 | True | reloaded | 0.0164 | 0.0164 | 0.0128 | 144905.0000 |
| breast_cancer | 42 | r | 3.4220 | True | fallback_gate | -0.0024 | -0.0024 | -0.0293 | 153973.0000 |
| breast_cancer | 42 | r_bnd | 3.4220 | True | fallback_gate | -0.0070 | -0.0070 | -0.0894 | 144982.0000 |
| breast_cancer | 42 | r_bnd_grp | 3.4220 | True | fallback_gate | -0.0024 | -0.0024 | -0.0340 | 142617.0000 |
| breast_cancer | 42 | r_bnd_grp_perm | -0.7084 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 42 | r_bnd_grp_rand | 3.4220 | True | fallback_gate | 0.0116 | 0.0116 | -0.0490 | 144358.0000 |
| breast_cancer | 123 | r | 3.8195 | True | fallback_gate | 0.0047 | 0.0047 | -0.0469 | 149541.0000 |
| breast_cancer | 123 | r_bnd | 3.8195 | True | fallback_gate | 0.0071 | 0.0071 | -0.0348 | 144948.0000 |
| breast_cancer | 123 | r_bnd_grp | 3.8195 | True | fallback_gate | 0.0142 | 0.0142 | -0.0462 | 143909.0000 |
| breast_cancer | 123 | r_bnd_grp_perm | 1.3608 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 123 | r_bnd_grp_rand | 3.8195 | True | fallback_gate | 0.0071 | 0.0071 | -0.0293 | 144144.0000 |
| breast_cancer | 2024 | r | 3.4839 | True | fallback_gate | -0.0094 | -0.0094 | -0.0481 | 295996.0000 |
| breast_cancer | 2024 | r_bnd | 3.4839 | True | fallback_gate | 0.0235 | 0.0235 | -0.0291 | 289659.0000 |
| breast_cancer | 2024 | r_bnd_grp | 3.4839 | True | fallback_gate | 0.0046 | 0.0046 | -0.0571 | 290447.0000 |
| breast_cancer | 2024 | r_bnd_grp_perm | 3.4707 | True | fallback_gate | 0.0047 | 0.0047 | -0.0626 | 291743.0000 |
| breast_cancer | 2024 | r_bnd_grp_rand | 3.4839 | True | fallback_gate | -0.0141 | -0.0141 | -0.0905 | 287067.0000 |
| digits | 7 | r | 7.0501 | True | fallback_gate | -0.0238 | -0.0193 | -0.1043 | 1669716.0000 |
| digits | 7 | r_bnd | 7.0501 | True | fallback_gate | -0.0163 | -0.0074 | -0.0905 | 1611421.0000 |
| digits | 7 | r_bnd_grp | 7.0501 | True | fallback_gate | -0.0193 | -0.0163 | -0.1123 | 1622088.0000 |
| digits | 7 | r_bnd_grp_perm | 0.7994 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 7 | r_bnd_grp_rand | 7.0501 | True | fallback_gate | -0.0200 | -0.0207 | -0.1236 | 1623934.0000 |
| digits | 11 | r | 6.7044 | True | fallback_gate | -0.0008 | -0.0082 | -0.0846 | 1668510.0000 |
| digits | 11 | r_bnd | 6.7044 | True | fallback_gate | 0.0119 | 0.0060 | -0.0607 | 1616235.0000 |
| digits | 11 | r_bnd_grp | 6.7044 | True | fallback_gate | -0.0082 | -0.0111 | -0.1091 | 1628102.0000 |
| digits | 11 | r_bnd_grp_perm | -0.4210 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 11 | r_bnd_grp_rand | 6.7044 | True | fallback_gate | 0.0097 | 0.0052 | -0.0644 | 1622992.0000 |
| digits | 42 | r | 6.9371 | True | fallback_gate | -0.0059 | -0.0059 | -0.0282 | 1648729.0000 |
| digits | 42 | r_bnd | 6.9371 | True | fallback_gate | -0.0186 | -0.0193 | -0.0824 | 1605773.0000 |
| digits | 42 | r_bnd_grp | 6.9371 | True | fallback_gate | -0.0245 | -0.0245 | -0.1135 | 1611818.0000 |
| digits | 42 | r_bnd_grp_perm | -0.9546 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 42 | r_bnd_grp_rand | 6.9371 | True | fallback_gate | -0.0156 | -0.0171 | -0.0919 | 1611893.0000 |
| digits | 123 | r | 6.5172 | True | fallback_gate | -0.0141 | -0.0148 | -0.1291 | 2499447.0000 |
| digits | 123 | r_bnd | 6.5172 | True | fallback_gate | -0.0164 | -0.0186 | -0.0983 | 2425237.0000 |
| digits | 123 | r_bnd_grp | 6.5172 | True | fallback_gate | -0.0060 | -0.0134 | -0.0768 | 2442709.0000 |
| digits | 123 | r_bnd_grp_perm | 0.1555 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 123 | r_bnd_grp_rand | 6.5172 | True | fallback_gate | -0.0208 | -0.0216 | -0.1276 | 2445378.0000 |
| digits | 2024 | r | 6.5568 | True | fallback_gate | -0.0022 | -0.0060 | -0.0372 | 1650956.0000 |
| digits | 2024 | r_bnd | 6.5568 | True | fallback_gate | -0.0334 | -0.0378 | -0.1333 | 1607864.0000 |
| digits | 2024 | r_bnd_grp | 6.5568 | True | fallback_gate | -0.0260 | -0.0282 | -0.0890 | 1615321.0000 |
| digits | 2024 | r_bnd_grp_perm | -1.0233 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 2024 | r_bnd_grp_rand | 6.5568 | True | fallback_gate | 0.0052 | 0.0029 | -0.0593 | 1618833.0000 |
| iris | 7 | r | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_bnd | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_bnd_grp | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_bnd_grp_perm | -0.4750 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_bnd_grp_rand | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_bnd | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_bnd_grp | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_bnd_grp_perm | 0.3989 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_bnd_grp_rand | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_bnd | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_bnd_grp | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_bnd_grp_perm | 1.1525 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_bnd_grp_rand | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_bnd | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_bnd_grp | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_bnd_grp_perm | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_bnd_grp_rand | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_bnd | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_bnd_grp | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_bnd_grp_perm | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_bnd_grp_rand | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 7 | r | 5.2453 | True | fallback_gate | 0.0074 | 0.0074 | -0.1115 | 56176.0000 |
| wine | 7 | r_bnd | 5.2453 | True | fallback_gate | -0.0752 | -0.0752 | -0.2924 | 54448.0000 |
| wine | 7 | r_bnd_grp | 5.2453 | True | fallback_gate | -0.0527 | -0.0527 | -0.2147 | 55378.0000 |
| wine | 7 | r_bnd_grp_perm | 0.2375 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 7 | r_bnd_grp_rand | 5.2453 | True | fallback_gate | -0.0604 | -0.0604 | -0.2174 | 56006.0000 |
| wine | 11 | r | 4.6021 | True | fallback_gate | -0.0006 | -0.0006 | -0.1458 | 56147.0000 |
| wine | 11 | r_bnd | 4.6021 | True | fallback_gate | 0.0373 | 0.0373 | -0.0477 | 55523.0000 |
| wine | 11 | r_bnd_grp | 4.6021 | True | fallback_gate | 0.0442 | 0.0442 | -0.0483 | 55782.0000 |
| wine | 11 | r_bnd_grp_perm | -0.9779 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 11 | r_bnd_grp_rand | 4.6021 | True | reloaded | 0.0524 | 0.0524 | 0.0248 | 56872.0000 |
| wine | 42 | r | 4.3855 | True | fallback_gate | -0.0217 | -0.0217 | -0.2304 | 115144.0000 |
| wine | 42 | r_bnd | 4.3855 | True | fallback_gate | -0.0219 | -0.0219 | -0.1254 | 114416.0000 |
| wine | 42 | r_bnd_grp | 4.3855 | True | fallback_gate | -0.0453 | -0.0453 | -0.1509 | 112792.0000 |
| wine | 42 | r_bnd_grp_perm | -0.5154 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 42 | r_bnd_grp_rand | 4.3855 | True | fallback_gate | -0.0228 | -0.0228 | -0.1109 | 113010.0000 |
| wine | 123 | r | 4.3417 | True | fallback_gate | -0.0681 | -0.0681 | -0.2161 | 57983.0000 |
| wine | 123 | r_bnd | 4.3417 | True | fallback_gate | -0.0379 | -0.0379 | -0.2697 | 57334.0000 |
| wine | 123 | r_bnd_grp | 4.3417 | True | fallback_gate | 0.0074 | 0.0074 | -0.0626 | 57651.0000 |
| wine | 123 | r_bnd_grp_perm | 1.2046 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 123 | r_bnd_grp_rand | 4.3417 | True | fallback_gate | -0.0308 | -0.0308 | -0.1561 | 56111.0000 |
| wine | 2024 | r | 4.7342 | True | fallback_gate | -0.0071 | -0.0071 | -0.1832 | 229810.0000 |
| wine | 2024 | r_bnd | 4.7342 | True | fallback_gate | -0.0296 | -0.0296 | -0.2421 | 228671.0000 |
| wine | 2024 | r_bnd_grp | 4.7342 | True | fallback_gate | -0.0236 | -0.0236 | -0.1970 | 228107.0000 |
| wine | 2024 | r_bnd_grp_perm | -0.7553 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 2024 | r_bnd_grp_rand | 4.7342 | True | fallback_gate | 0.0080 | 0.0080 | -0.1118 | 231065.0000 |

## Hierarquia conjunta por unidade

| dataset | seed | nivel1_R+bnd+grp_vs_O_soft+bnd | nivel2_vs_Original_canonico_e_C4.5 |
|---|---|---|---|
| breast_cancer | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| breast_cancer | 11 | NO_GAIN | NOT_SATISFIED |
| breast_cancer | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| breast_cancer | 123 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| breast_cancer | 2024 | EQUIVALENT | NOT_SATISFIED |
| digits | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| digits | 11 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| digits | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| digits | 123 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| digits | 2024 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 11 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 123 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 2024 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 11 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 42 | EQUIVALENT | NOT_SATISFIED |
| wine | 123 | EQUIVALENT | NOT_SATISFIED |
| wine | 2024 | EQUIVALENT | NOT_SATISFIED |

Contagens Nível 1: {"EQUIVALENT": 19, "NO_GAIN": 1}

Contagens Nível 2: {"HIERARCHY_INFEASIBLE": 15, "NOT_SATISFIED": 5}

## Leitura pré-registada

- Fronteira (não ontológica) útil = TRADEOFF (Δacc=-0.0006, Δfid=+0.0031)
- P1–P3 sem dano (R ≥ O_soft em média) = SIM (Δacc=+0.0000, Δfid=+0.0000)
- Ganho ontológico observado (R+bnd+grp > O_soft+bnd, > perm e > rand em acc E fid) = NÃO (vs O_soft+bnd Δacc=-0.0003, Δfid=-0.0003; vs perm Δacc=-0.0003, Δfid=-0.0003; vs rand Δacc=+0.0015, Δfid=+0.0015)
- Efeito isolado dos grupos OWL na covariância (R+bnd+grp − R+bnd): Δacc=-0.0003, Δfid=-0.0003
- Estado: observed_only (DEV; unidade de inferência = dataset).
