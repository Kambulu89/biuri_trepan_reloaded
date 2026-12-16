# Ablação v3.4 — tabelas reconstruídas dos brutos

Unidades: 20 (breast_cancer, digits, iris, wine); estado `observed_only` (DEV).

## Médias por dataset e braço (accuracy principal; `ll_*` = árvore podada pelo MDL nos braços com folhas lineares)

| dataset | arm | accuracy_real_labels | fidelity_to_oracle | balanced_accuracy_real_labels | macro_f1_real_labels | node_count | depth | ll_node_count | ll_depth | ll_linear_leaves | ll_linear_params | ll_linear_blocked_by_support | ll_constant_prunes_blocked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | AS-TREPAN | 0.9371 | 0.9385 | 0.9337 | 0.9327 | 30.2000 | 7.0000 | 19.0000 | 5.6000 | 9.4000 | 26.4000 | 0.0000 | 0.0000 |
| breast_cancer | C4.5 | 0.9301 | 0.9231 | 0.9212 | 0.9243 | 17.0000 | 5.6000 |  |  |  |  |  |  |
| breast_cancer | MLP | 0.9622 |  | 0.9607 | 0.9596 |  |  |  |  |  |  |  |  |
| breast_cancer | O_soft | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |  |  |  |  |  |  |
| breast_cancer | O_soft+LL | 0.9343 | 0.9413 | 0.9276 | 0.9292 | 30.6000 | 7.4000 | 24.2000 | 6.2000 | 11.4000 | 32.8000 | 0.0000 | 0.0000 |
| breast_cancer | R | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |  |  |  |  |  |  |
| breast_cancer | R+cm | 0.9399 | 0.9385 | 0.9352 | 0.9355 | 31.0000 | 6.8000 |  |  |  |  |  |  |
| breast_cancer | R+cm perm | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |  |  |  |  |  |  |
| breast_cancer | R+cm rand | 0.9385 | 0.9371 | 0.9333 | 0.9339 | 31.0000 | 7.2000 |  |  |  |  |  |  |
| breast_cancer | R_v2 | 0.9357 | 0.9259 | 0.9318 | 0.9310 | 30.6000 | 7.8000 |  |  |  |  |  |  |
| breast_cancer | Original | 0.9329 | 0.9371 | 0.9296 | 0.9282 | 32.2000 | 7.0000 |  |  |  |  |  |  |
| digits | AS-TREPAN | 0.8436 | 0.8373 | 0.8428 | 0.8414 | 241.8000 | 13.4000 | 240.6000 | 13.4000 | 2.0000 | 22.2000 | 156.6000 | 16.0000 |
| digits | C4.5 | 0.8529 | 0.8431 | 0.8524 | 0.8527 | 169.4000 | 15.2000 |  |  |  |  |  |  |
| digits | MLP | 0.9596 |  | 0.9594 | 0.9595 |  |  |  |  |  |  |  |  |
| digits | O_soft | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |  |  |  |  |  |  |
| digits | O_soft+LL | 0.8373 | 0.8351 | 0.8367 | 0.8365 | 237.4000 | 12.2000 | 237.0000 | 12.2000 | 1.6000 | 16.6000 | 152.2000 | 13.8000 |
| digits | R | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |  |  |  |  |  |  |
| digits | R+cm | 0.8382 | 0.8342 | 0.8374 | 0.8361 | 240.2000 | 13.0000 |  |  |  |  |  |  |
| digits | R+cm perm | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |  |  |  |  |  |  |
| digits | R+cm rand | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |  |  |  |  |  |  |
| digits | R_v2 | 0.8236 | 0.8227 | 0.8228 | 0.8222 | 235.4000 | 12.2000 |  |  |  |  |  |  |
| digits | Original | 0.8227 | 0.8227 | 0.8217 | 0.8206 | 231.8000 | 12.4000 |  |  |  |  |  |  |
| iris | AS-TREPAN | 0.9368 | 0.9368 | 0.9368 | 0.9364 | 41.0000 | 9.6000 | 40.6000 | 9.6000 | 1.6000 | 6.0000 | 24.0000 | 0.0000 |
| iris | C4.5 | 0.9579 | 0.9684 | 0.9581 | 0.9580 | 8.6000 | 3.8000 |  |  |  |  |  |  |
| iris | MLP | 0.9368 |  | 0.9368 | 0.9374 |  |  |  |  |  |  |  |  |
| iris | O_soft | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| iris | O_soft+LL | 0.9368 | 0.9368 | 0.9368 | 0.9364 | 41.0000 | 9.6000 | 40.6000 | 9.6000 | 1.6000 | 6.0000 | 24.0000 | 0.0000 |
| iris | R | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| iris | R+cm | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| iris | R+cm perm | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| iris | R+cm rand | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| iris | R_v2 | 0.9526 | 0.9526 | 0.9530 | 0.9529 | 40.6000 | 9.8000 |  |  |  |  |  |  |
| iris | Original | 0.9316 | 0.9632 | 0.9321 | 0.9319 | 42.2000 | 10.2000 |  |  |  |  |  |  |
| wine | AS-TREPAN | 0.9556 | 0.9422 | 0.9589 | 0.9558 | 41.4000 | 9.2000 | 41.0000 | 9.2000 | 1.8000 | 8.0000 | 24.2000 | 0.8000 |
| wine | C4.5 | 0.9289 | 0.9156 | 0.9319 | 0.9287 | 9.8000 | 3.6000 |  |  |  |  |  |  |
| wine | MLP | 0.9689 |  | 0.9678 | 0.9686 |  |  |  |  |  |  |  |  |
| wine | O_soft | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |  |  |  |  |  |  |
| wine | O_soft+LL | 0.9556 | 0.9422 | 0.9589 | 0.9558 | 41.4000 | 9.2000 | 41.0000 | 9.2000 | 1.8000 | 8.0000 | 24.2000 | 0.8000 |
| wine | R | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |  |  |  |  |  |  |
| wine | R+cm | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |  |  |  |  |  |  |
| wine | R+cm perm | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |  |  |  |  |  |  |
| wine | R+cm rand | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |  |  |  |  |  |  |
| wine | R_v2 | 0.9022 | 0.8889 | 0.9011 | 0.9037 | 41.0000 | 9.6000 |  |  |  |  |  |  |
| wine | Original | 0.9289 | 0.9200 | 0.9274 | 0.9286 | 38.2000 | 9.2000 |  |  |  |  |  |  |

## Contrastes emparelhados (média por dataset; média entre datasets)

| contraste | métrica | breast_cancer | digits | iris | wine | média_datasets |
|---|---|---|---|---|---|---|
| O_soft − Original | acc | 0.0028 | 0.0156 | 0.0105 | 0.0178 | 0.0117 |
| O_soft − Original | fid | 0.0056 | 0.0133 | -0.0105 | 0.0133 | 0.0054 |
| O_soft − Original | BA | 0.0007 | 0.0160 | 0.0107 | 0.0222 | 0.0124 |
| O_soft − Original | F1m | 0.0027 | 0.0170 | 0.0099 | 0.0180 | 0.0119 |
| O_soft − Original | nós | -1.6000 | 5.6000 | -1.2000 | 3.2000 | 1.5000 |
| O_soft − Original | prof | 0.4000 | -0.2000 | -0.6000 | 0.0000 | -0.1000 |
| O_soft+LL − O_soft | acc | -0.0014 | -0.0009 | -0.0053 | 0.0089 | 0.0003 |
| O_soft+LL − O_soft | fid | -0.0014 | -0.0009 | -0.0158 | 0.0089 | -0.0023 |
| O_soft+LL − O_soft | BA | -0.0027 | -0.0009 | -0.0060 | 0.0093 | -0.0001 |
| O_soft+LL − O_soft | F1m | -0.0017 | -0.0011 | -0.0055 | 0.0092 | 0.0002 |
| O_soft+LL − O_soft | nós | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| O_soft+LL − O_soft | prof | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | acc | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | fid | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | BA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | F1m | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | nós | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R − O_soft | prof | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R+cm − O_soft | acc | 0.0042 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| R+cm − O_soft | fid | -0.0042 | -0.0018 | 0.0000 | 0.0000 | -0.0015 |
| R+cm − O_soft | BA | 0.0049 | -0.0002 | 0.0000 | 0.0000 | 0.0012 |
| R+cm − O_soft | F1m | 0.0046 | -0.0015 | 0.0000 | 0.0000 | 0.0008 |
| R+cm − O_soft | nós | 0.4000 | 2.8000 | 0.0000 | 0.0000 | 0.8000 |
| R+cm − O_soft | prof | -0.6000 | 0.8000 | 0.0000 | 0.0000 | 0.0500 |
| R+cm − R | acc | 0.0042 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| R+cm − R | fid | -0.0042 | -0.0018 | 0.0000 | 0.0000 | -0.0015 |
| R+cm − R | BA | 0.0049 | -0.0002 | 0.0000 | 0.0000 | 0.0012 |
| R+cm − R | F1m | 0.0046 | -0.0015 | 0.0000 | 0.0000 | 0.0008 |
| R+cm − R | nós | 0.4000 | 2.8000 | 0.0000 | 0.0000 | 0.8000 |
| R+cm − R | prof | -0.6000 | 0.8000 | 0.0000 | 0.0000 | 0.0500 |
| R+cm − perm | acc | 0.0042 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| R+cm − perm | fid | -0.0042 | -0.0018 | 0.0000 | 0.0000 | -0.0015 |
| R+cm − perm | BA | 0.0049 | -0.0002 | 0.0000 | 0.0000 | 0.0012 |
| R+cm − perm | F1m | 0.0046 | -0.0015 | 0.0000 | 0.0000 | 0.0008 |
| R+cm − perm | nós | 0.4000 | 2.8000 | 0.0000 | 0.0000 | 0.8000 |
| R+cm − perm | prof | -0.6000 | 0.8000 | 0.0000 | 0.0000 | 0.0500 |
| R+cm − rand | acc | 0.0014 | 0.0000 | 0.0000 | 0.0000 | 0.0003 |
| R+cm − rand | fid | 0.0014 | -0.0018 | 0.0000 | 0.0000 | -0.0001 |
| R+cm − rand | BA | 0.0019 | -0.0002 | 0.0000 | 0.0000 | 0.0004 |
| R+cm − rand | F1m | 0.0016 | -0.0015 | 0.0000 | 0.0000 | 0.0000 |
| R+cm − rand | nós | 0.0000 | 2.8000 | 0.0000 | 0.0000 | 0.7000 |
| R+cm − rand | prof | -0.4000 | 0.8000 | 0.0000 | 0.0000 | 0.1000 |
| AS-TREPAN − O_soft+LL | acc | 0.0028 | 0.0062 | 0.0000 | 0.0000 | 0.0023 |
| AS-TREPAN − O_soft+LL | fid | -0.0028 | 0.0022 | 0.0000 | 0.0000 | -0.0001 |
| AS-TREPAN − O_soft+LL | BA | 0.0061 | 0.0060 | 0.0000 | 0.0000 | 0.0030 |
| AS-TREPAN − O_soft+LL | F1m | 0.0035 | 0.0049 | 0.0000 | 0.0000 | 0.0021 |
| AS-TREPAN − O_soft+LL | nós | -0.4000 | 4.4000 | 0.0000 | 0.0000 | 1.0000 |
| AS-TREPAN − O_soft+LL | prof | -0.4000 | 1.2000 | 0.0000 | 0.0000 | 0.2000 |
| AS-TREPAN − Original | acc | 0.0042 | 0.0209 | 0.0053 | 0.0267 | 0.0143 |
| AS-TREPAN − Original | fid | 0.0014 | 0.0147 | -0.0263 | 0.0222 | 0.0030 |
| AS-TREPAN − Original | BA | 0.0041 | 0.0211 | 0.0047 | 0.0315 | 0.0153 |
| AS-TREPAN − Original | F1m | 0.0045 | 0.0208 | 0.0045 | 0.0272 | 0.0142 |
| AS-TREPAN − Original | nós | -2.0000 | 10.0000 | -1.2000 | 3.2000 | 2.5000 |
| AS-TREPAN − Original | prof | 0.0000 | 1.0000 | -0.6000 | 0.0000 | 0.1000 |
| Original − C4.5 | acc | 0.0028 | -0.0302 | -0.0263 | -0.0000 | -0.0134 |
| Original − C4.5 | fid | 0.0140 | -0.0204 | -0.0053 | 0.0044 | -0.0018 |
| Original − C4.5 | BA | 0.0084 | -0.0307 | -0.0261 | -0.0044 | -0.0132 |
| Original − C4.5 | F1m | 0.0039 | -0.0321 | -0.0261 | -0.0001 | -0.0136 |
| Original − C4.5 | nós | 15.2000 | 62.4000 | 33.6000 | 28.4000 | 34.9000 |
| Original − C4.5 | prof | 1.4000 | -2.8000 | 6.4000 | 5.6000 | 2.6500 |
| R_v2 − C4.5 | acc | 0.0056 | -0.0293 | -0.0053 | -0.0267 | -0.0139 |
| R_v2 − C4.5 | fid | 0.0028 | -0.0204 | -0.0158 | -0.0267 | -0.0150 |
| R_v2 − C4.5 | BA | 0.0106 | -0.0296 | -0.0051 | -0.0307 | -0.0137 |
| R_v2 − C4.5 | F1m | 0.0067 | -0.0305 | -0.0051 | -0.0250 | -0.0135 |
| R_v2 − C4.5 | nós | 13.6000 | 66.0000 | 32.0000 | 31.2000 | 35.7000 |
| R_v2 − C4.5 | prof | 2.2000 | -3.0000 | 6.0000 | 6.0000 | 2.8000 |
| O_soft − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| O_soft − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| O_soft − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| O_soft − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| O_soft − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| O_soft − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| O_soft+LL − C4.5 | acc | 0.0042 | -0.0156 | -0.0211 | 0.0267 | -0.0014 |
| O_soft+LL − C4.5 | fid | 0.0182 | -0.0080 | -0.0316 | 0.0267 | 0.0013 |
| O_soft+LL − C4.5 | BA | 0.0064 | -0.0156 | -0.0214 | 0.0270 | -0.0009 |
| O_soft+LL − C4.5 | F1m | 0.0049 | -0.0162 | -0.0216 | 0.0270 | -0.0015 |
| O_soft+LL − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| O_soft+LL − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| R − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| R − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| R − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| R − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| R − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| R − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| R+cm − C4.5 | acc | 0.0098 | -0.0147 | -0.0158 | 0.0178 | -0.0007 |
| R+cm − C4.5 | fid | 0.0154 | -0.0089 | -0.0158 | 0.0178 | 0.0021 |
| R+cm − C4.5 | BA | 0.0140 | -0.0149 | -0.0154 | 0.0178 | 0.0004 |
| R+cm − C4.5 | F1m | 0.0112 | -0.0166 | -0.0161 | 0.0178 | -0.0009 |
| R+cm − C4.5 | nós | 14.0000 | 70.8000 | 32.4000 | 31.6000 | 37.2000 |
| R+cm − C4.5 | prof | 1.2000 | -2.2000 | 5.8000 | 5.6000 | 2.6000 |
| R+cm perm − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| R+cm perm − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| R+cm perm − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| R+cm perm − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| R+cm perm − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| R+cm perm − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| R+cm rand − C4.5 | acc | 0.0084 | -0.0147 | -0.0158 | 0.0178 | -0.0011 |
| R+cm rand − C4.5 | fid | 0.0140 | -0.0071 | -0.0158 | 0.0178 | 0.0022 |
| R+cm rand − C4.5 | BA | 0.0121 | -0.0147 | -0.0154 | 0.0178 | -0.0001 |
| R+cm rand − C4.5 | F1m | 0.0096 | -0.0151 | -0.0161 | 0.0178 | -0.0009 |
| R+cm rand − C4.5 | nós | 14.0000 | 68.0000 | 32.4000 | 31.6000 | 36.5000 |
| R+cm rand − C4.5 | prof | 1.6000 | -3.0000 | 5.8000 | 5.6000 | 2.5000 |
| AS-TREPAN − C4.5 | acc | 0.0070 | -0.0093 | -0.0211 | 0.0267 | 0.0008 |
| AS-TREPAN − C4.5 | fid | 0.0154 | -0.0058 | -0.0316 | 0.0267 | 0.0012 |
| AS-TREPAN − C4.5 | BA | 0.0125 | -0.0096 | -0.0214 | 0.0270 | 0.0022 |
| AS-TREPAN − C4.5 | F1m | 0.0084 | -0.0113 | -0.0216 | 0.0270 | 0.0006 |
| AS-TREPAN − C4.5 | nós | 13.2000 | 72.4000 | 32.4000 | 31.6000 | 37.4000 |
| AS-TREPAN − C4.5 | prof | 1.4000 | -1.8000 | 5.8000 | 5.6000 | 2.7500 |

## Elegibilidade z(O, D) e decisões da porta D1

| arm | fallback_gate | fallback_ineligible | reloaded |
|---|---|---|---|
| as_trepan | 8 | 5 | 7 |
| r | 15 | 5 | 0 |
| r_cm | 12 | 5 | 3 |
| r_cm_perm | 1 | 19 | 0 |
| r_cm_rand | 13 | 5 | 2 |

| dataset | seed | arm | z | eligible | decision | gate_mean_delta_acc | gate_mean_delta_fid | gate_lcb | gate_queries |
|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | 7 | as_trepan | 3.3586 | True | reloaded | 0.0048 | 0.0404 | 0.0068 | 303143.0000 |
| breast_cancer | 7 | r | 3.3586 | True | fallback_gate | -0.0024 | -0.0267 | -0.0715 | 156905.0000 |
| breast_cancer | 7 | r_cm | 3.3586 | True | fallback_gate | 0.0047 | -0.0136 | -0.0276 | 159418.0000 |
| breast_cancer | 7 | r_cm_perm | -1.2083 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 7 | r_cm_rand | 3.3586 | True | fallback_gate | 0.0094 | -0.0028 | -0.0035 | 158831.0000 |
| breast_cancer | 11 | as_trepan | 2.9531 | True | reloaded | -0.0164 | 0.0696 | 0.0038 | 294255.0000 |
| breast_cancer | 11 | r | 2.9531 | True | fallback_gate | -0.0001 | -0.0034 | -0.0630 | 153140.0000 |
| breast_cancer | 11 | r_cm | 2.9531 | True | fallback_gate | 0.0070 | 0.0281 | -0.0049 | 154187.0000 |
| breast_cancer | 11 | r_cm_perm | -1.1959 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 11 | r_cm_rand | 2.9531 | True | fallback_gate | 0.0047 | -0.0150 | -0.0351 | 155231.0000 |
| breast_cancer | 42 | as_trepan | 3.4220 | True | reloaded | 0.0000 | 0.0596 | 0.0323 | 312132.0000 |
| breast_cancer | 42 | r | 3.4220 | True | fallback_gate | -0.0024 | -0.0135 | -0.0822 | 158233.0000 |
| breast_cancer | 42 | r_cm | 3.4220 | True | fallback_gate | 0.0094 | 0.0062 | -0.0241 | 158603.0000 |
| breast_cancer | 42 | r_cm_perm | -0.7084 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 42 | r_cm_rand | 3.4220 | True | fallback_gate | 0.0117 | -0.0107 | -0.0626 | 158712.0000 |
| breast_cancer | 123 | as_trepan | 3.8195 | True | fallback_gate | -0.0023 | 0.0504 | -0.0055 | 287501.0000 |
| breast_cancer | 123 | r | 3.8195 | True | fallback_gate | 0.0047 | 0.0005 | -0.0209 | 153801.0000 |
| breast_cancer | 123 | r_cm | 3.8195 | True | reloaded | 0.0281 | 0.0465 | 0.0406 | 154620.0000 |
| breast_cancer | 123 | r_cm_perm | 1.3608 | False | fallback_ineligible |  |  |  | 0.0000 |
| breast_cancer | 123 | r_cm_rand | 3.8195 | True | reloaded | 0.0329 | 0.0461 | 0.0301 | 153933.0000 |
| breast_cancer | 2024 | as_trepan | 3.4839 | True | reloaded | 0.0141 | 0.0586 | 0.0421 | 583816.0000 |
| breast_cancer | 2024 | r | 3.4839 | True | fallback_gate | -0.0094 | 0.0037 | -0.0497 | 300256.0000 |
| breast_cancer | 2024 | r_cm | 3.4839 | True | fallback_gate | -0.0071 | 0.0488 | -0.0044 | 299323.0000 |
| breast_cancer | 2024 | r_cm_perm | 3.4707 | True | fallback_gate | 0.0140 | -0.0024 | -0.0192 | 302747.0000 |
| breast_cancer | 2024 | r_cm_rand | 3.4839 | True | reloaded | 0.0187 | 0.0535 | 0.0276 | 303374.0000 |
| digits | 7 | as_trepan | 7.0501 | True | fallback_gate | 0.0044 | -0.0064 | -0.0555 | 3302672.0000 |
| digits | 7 | r | 7.0501 | True | fallback_gate | -0.0238 | -0.0129 | -0.0756 | 1683186.0000 |
| digits | 7 | r_cm | 7.0501 | True | fallback_gate | 0.0037 | -0.0063 | -0.0549 | 1683770.0000 |
| digits | 7 | r_cm_perm | 0.7994 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 7 | r_cm_rand | 7.0501 | True | fallback_gate | 0.0059 | -0.0014 | -0.0289 | 1686503.0000 |
| digits | 11 | as_trepan | 6.7044 | True | reloaded | 0.0282 | 0.0091 | 0.0140 | 3294717.0000 |
| digits | 11 | r | 6.7044 | True | fallback_gate | -0.0008 | -0.0125 | -0.0553 | 1681980.0000 |
| digits | 11 | r_cm | 6.7044 | True | reloaded | 0.0275 | 0.0125 | 0.0144 | 1677837.0000 |
| digits | 11 | r_cm_perm | -0.4210 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 11 | r_cm_rand | 6.7044 | True | fallback_gate | 0.0015 | -0.0019 | -0.0309 | 1676564.0000 |
| digits | 42 | as_trepan | 6.9371 | True | reloaded | 0.0067 | 0.0222 | 0.0009 | 3245989.0000 |
| digits | 42 | r | 6.9371 | True | fallback_gate | -0.0059 | 0.0025 | -0.0306 | 1662199.0000 |
| digits | 42 | r_cm | 6.9371 | True | fallback_gate | 0.0045 | 0.0217 | -0.0011 | 1655997.0000 |
| digits | 42 | r_cm_perm | -0.9546 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 42 | r_cm_rand | 6.9371 | True | fallback_gate | 0.0082 | 0.0116 | -0.0244 | 1666900.0000 |
| digits | 123 | as_trepan | 6.5172 | True | reloaded | 0.0186 | 0.0068 | 0.0203 | 4959428.0000 |
| digits | 123 | r | 6.5172 | True | fallback_gate | -0.0141 | 0.0012 | -0.0543 | 2512917.0000 |
| digits | 123 | r_cm | 6.5172 | True | reloaded | 0.0186 | 0.0068 | 0.0200 | 2524039.0000 |
| digits | 123 | r_cm_perm | 0.1555 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 123 | r_cm_rand | 6.5172 | True | fallback_gate | -0.0015 | 0.0096 | -0.0107 | 2518488.0000 |
| digits | 2024 | as_trepan | 6.5568 | True | fallback_gate | -0.0074 | 0.0114 | -0.0189 | 3258729.0000 |
| digits | 2024 | r | 6.5568 | True | fallback_gate | -0.0022 | 0.0039 | -0.0202 | 1664426.0000 |
| digits | 2024 | r_cm | 6.5568 | True | fallback_gate | -0.0067 | 0.0125 | -0.0180 | 1660389.0000 |
| digits | 2024 | r_cm_perm | -1.0233 | False | fallback_ineligible |  |  |  | 0.0000 |
| digits | 2024 | r_cm_rand | 6.5568 | True | fallback_gate | -0.0037 | -0.0005 | -0.0291 | 1662714.0000 |
| iris | 7 | as_trepan | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_cm | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_cm_perm | -0.4750 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 7 | r_cm_rand | -0.9116 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | as_trepan | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_cm | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_cm_perm | 0.3989 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 11 | r_cm_rand | -1.3367 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | as_trepan | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_cm | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_cm_perm | 1.1525 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 42 | r_cm_rand | -1.1447 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | as_trepan | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_cm | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_cm_perm | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 123 | r_cm_rand | -1.3541 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | as_trepan | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_cm | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_cm_perm | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| iris | 2024 | r_cm_rand | -1.0084 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 7 | as_trepan | 5.2453 | True | fallback_gate | -0.0074 | -0.0161 | -0.0839 | 113064.0000 |
| wine | 7 | r | 5.2453 | True | fallback_gate | 0.0074 | -0.0218 | -0.1065 | 57506.0000 |
| wine | 7 | r_cm | 5.2453 | True | fallback_gate | 0.0000 | -0.0232 | -0.1030 | 57629.0000 |
| wine | 7 | r_cm_perm | 0.2375 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 7 | r_cm_rand | 5.2453 | True | fallback_gate | 0.0071 | -0.0386 | -0.1023 | 57997.0000 |
| wine | 11 | as_trepan | 4.6021 | True | fallback_gate | -0.0006 | 0.0317 | -0.0582 | 114580.0000 |
| wine | 11 | r | 4.6021 | True | fallback_gate | -0.0006 | 0.0360 | -0.0636 | 57477.0000 |
| wine | 11 | r_cm | 4.6021 | True | fallback_gate | -0.0006 | 0.0391 | -0.0550 | 57405.0000 |
| wine | 11 | r_cm_perm | -0.9779 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 11 | r_cm_rand | 4.6021 | True | fallback_gate | -0.0006 | 0.0345 | -0.0636 | 57478.0000 |
| wine | 42 | as_trepan | 4.3855 | True | fallback_gate | -0.0291 | 0.0134 | -0.1613 | 230515.0000 |
| wine | 42 | r | 4.3855 | True | fallback_gate | -0.0217 | -0.0120 | -0.1765 | 116474.0000 |
| wine | 42 | r_cm | 4.3855 | True | fallback_gate | -0.0291 | -0.0075 | -0.1961 | 115366.0000 |
| wine | 42 | r_cm_perm | -0.5154 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 42 | r_cm_rand | 4.3855 | True | fallback_gate | -0.0291 | 0.0122 | -0.1624 | 114481.0000 |
| wine | 123 | as_trepan | 4.3417 | True | fallback_gate | -0.0154 | -0.0407 | -0.1038 | 115127.0000 |
| wine | 123 | r | 4.3417 | True | fallback_gate | -0.0681 | -0.0329 | -0.1680 | 59313.0000 |
| wine | 123 | r_cm | 4.3417 | True | fallback_gate | -0.0305 | -0.0288 | -0.1297 | 58470.0000 |
| wine | 123 | r_cm_perm | 1.2046 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 123 | r_cm_rand | 4.3417 | True | fallback_gate | -0.0533 | -0.0210 | -0.1408 | 59762.0000 |
| wine | 2024 | as_trepan | 4.7342 | True | fallback_gate | 0.0080 | -0.0212 | -0.1265 | 451582.0000 |
| wine | 2024 | r | 4.7342 | True | fallback_gate | -0.0071 | -0.0263 | -0.1423 | 231140.0000 |
| wine | 2024 | r_cm | 4.7342 | True | fallback_gate | 0.0154 | -0.0335 | -0.1111 | 232331.0000 |
| wine | 2024 | r_cm_perm | -0.7553 | False | fallback_ineligible |  |  |  | 0.0000 |
| wine | 2024 | r_cm_rand | 4.7342 | True | fallback_gate | 0.0003 | -0.0221 | -0.1418 | 230264.0000 |

## Auditoria dos m-of-n conceituais (somas por dataset e braço; só o ajuste final, as dobras da porta não entram)

| dataset | arm | nodes | groups_tested | groups_accepted | candidates | winners | siblings_tested | active_siblings | literals_missing | families_lt2_literals |
|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | as_trepan | 76 | 228 | 217 | 724 | 38 | 2508 | 1774 | 0 | 0 |
| breast_cancer | r_cm | 15 | 45 | 40 | 157 | 11 | 495 | 333 | 0 | 0 |
| breast_cancer | r_cm_rand | 46 | 138 | 133 | 437 | 20 | 3818 | 2245 | 0 | 0 |
| digits | as_trepan | 381 | 1143 | 1032 | 3352 | 101 | 25527 | 12435 | 0 | 0 |
| digits | r_cm | 254 | 762 | 697 | 2359 | 63 | 17018 | 8235 | 0 | 0 |

## Hierarquia conjunta por unidade

| dataset | seed | nivel1_R+cm_vs_O_soft | nivel2_R+cm | nivel1_AS-TREPAN_vs_O_soft+LL | nivel2_AS-TREPAN |
|---|---|---|---|---|---|
| breast_cancer | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE | TRADEOFF | HIERARCHY_INFEASIBLE |
| breast_cancer | 11 | EQUIVALENT | TRADEOFF | ONTOLOGICAL_JOINT_GAIN | JOINT_HIERARCHY_SATISFIED |
| breast_cancer | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE | NO_GAIN | HIERARCHY_INFEASIBLE |
| breast_cancer | 123 | TRADEOFF | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| breast_cancer | 2024 | EQUIVALENT | TRADEOFF | ONTOLOGICAL_JOINT_GAIN | NOT_SATISFIED |
| digits | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| digits | 11 | NO_GAIN | HIERARCHY_INFEASIBLE | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |
| digits | 123 | FIDELITY_ONLY_GAIN | HIERARCHY_INFEASIBLE | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 2024 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 11 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 42 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 123 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 2024 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 7 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 11 | EQUIVALENT | HIERARCHY_INFEASIBLE | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 42 | EQUIVALENT | NOT_SATISFIED | EQUIVALENT | NOT_SATISFIED |
| wine | 123 | EQUIVALENT | TRADEOFF | EQUIVALENT | JOINT_HIERARCHY_SATISFIED |
| wine | 2024 | EQUIVALENT | NOT_SATISFIED | EQUIVALENT | NOT_SATISFIED |

Contagens nivel1_R+cm_vs_O_soft: {"EQUIVALENT": 17, "TRADEOFF": 1, "NO_GAIN": 1, "FIDELITY_ONLY_GAIN": 1}

Contagens nivel2_R+cm: {"HIERARCHY_INFEASIBLE": 15, "TRADEOFF": 3, "NOT_SATISFIED": 2}

Contagens nivel1_AS-TREPAN_vs_O_soft+LL: {"EQUIVALENT": 13, "ONTOLOGICAL_JOINT_GAIN": 3, "NO_GAIN": 3, "TRADEOFF": 1}

Contagens nivel2_AS-TREPAN: {"HIERARCHY_INFEASIBLE": 15, "NOT_SATISFIED": 3, "JOINT_HIERARCHY_SATISFIED": 2}

## Leitura pré-registada

- v3.4-a ganho ontológico observado (R+cm > O_soft, > perm e > rand em acc E fid) = TRADEOFF (vs O_soft Δacc=+0.0010, Δfid=-0.0015; vs perm Δacc=+0.0010, Δfid=-0.0015; vs rand Δacc=+0.0003, Δfid=-0.0001)
- Efeito isolado do m-of-n conceitual (R+cm − R): Δacc=+0.0010, Δfid=-0.0015
- v3.4-b folhas lineares MDL úteis (O_soft+LL − O_soft) = TRADEOFF (Δacc=+0.0003, Δfid=-0.0023)
- AS-TREPAN vs O_soft+LL (parte ontológica) = TRADEOFF (Δacc=+0.0023, Δfid=-0.0001); vs Original canónico Δacc=+0.0143, Δfid=+0.0030
- Segurança da porta D1 (R ≥ O_soft) = SIM (Δacc=+0.0000, Δfid=+0.0000)
- Estado: observed_only (DEV; unidade de inferência = dataset).
