# Ablação v3.1 — tabelas reconstruídas dos brutos

Unidades: 20 (breast_cancer, digits, iris, wine); estado `observed_only` (DEV).

## Médias por dataset e braço (accuracy principal; BA, macro-F1, nós e profundidade ao lado)

| dataset | arm | accuracy_real_labels | fidelity_to_oracle | balanced_accuracy_real_labels | macro_f1_real_labels | node_count | depth |
|---|---|---|---|---|---|---|---|
| breast_cancer | C4.5 | 0.9301 | 0.9231 | 0.9212 | 0.9243 | 17.0000 | 5.6000 |
| breast_cancer | O_soft(0,5) | 0.9329 | 0.9343 | 0.9296 | 0.9282 | 31.4000 | 7.2000 |
| breast_cancer | O_soft(1,0) | 0.9357 | 0.9427 | 0.9303 | 0.9309 | 30.6000 | 7.4000 |
| breast_cancer | R_soft(0,5) | 0.9343 | 0.9357 | 0.9323 | 0.9299 | 29.4000 | 8.2000 |
| breast_cancer | R_soft(1,0) | 0.9357 | 0.9259 | 0.9318 | 0.9310 | 29.4000 | 7.4000 |
| breast_cancer | R_soft perm(0,5) | 0.9552 | 0.9343 | 0.9528 | 0.9520 | 28.6000 | 8.6000 |
| breast_cancer | R_soft perm(1,0) | 0.9343 | 0.9245 | 0.9323 | 0.9299 | 27.0000 | 7.2000 |
| breast_cancer | R_v2 | 0.9357 | 0.9259 | 0.9318 | 0.9310 | 30.6000 | 7.8000 |
| breast_cancer | Original | 0.9329 | 0.9371 | 0.9296 | 0.9282 | 32.2000 | 7.0000 |
| digits | C4.5 | 0.8529 | 0.8431 | 0.8524 | 0.8527 | 169.4000 | 15.2000 |
| digits | O_soft(0,5) | 0.8356 | 0.8333 | 0.8347 | 0.8339 | 231.8000 | 12.0000 |
| digits | O_soft(1,0) | 0.8382 | 0.8360 | 0.8377 | 0.8376 | 237.4000 | 12.2000 |
| digits | R_soft(0,5) | 0.8249 | 0.8218 | 0.8240 | 0.8234 | 229.4000 | 12.0000 |
| digits | R_soft(1,0) | 0.8218 | 0.8191 | 0.8211 | 0.8200 | 233.4000 | 12.2000 |
| digits | R_soft perm(0,5) | 0.8200 | 0.8147 | 0.8191 | 0.8184 | 234.2000 | 12.4000 |
| digits | R_soft perm(1,0) | 0.8156 | 0.8156 | 0.8147 | 0.8143 | 232.2000 | 12.0000 |
| digits | R_v2 | 0.8236 | 0.8227 | 0.8228 | 0.8222 | 235.4000 | 12.2000 |
| digits | Original | 0.8227 | 0.8227 | 0.8217 | 0.8206 | 231.8000 | 12.4000 |
| iris | C4.5 | 0.9579 | 0.9684 | 0.9581 | 0.9580 | 8.6000 | 3.8000 |
| iris | O_soft(0,5) | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.8000 | 9.4000 |
| iris | O_soft(1,0) | 0.9421 | 0.9526 | 0.9427 | 0.9419 | 41.0000 | 9.6000 |
| iris | R_soft(0,5) | 0.9263 | 0.9579 | 0.9274 | 0.9268 | 40.2000 | 10.0000 |
| iris | R_soft(1,0) | 0.9368 | 0.9579 | 0.9376 | 0.9372 | 39.0000 | 8.8000 |
| iris | R_soft perm(0,5) | 0.9474 | 0.9684 | 0.9479 | 0.9476 | 40.6000 | 8.8000 |
| iris | R_soft perm(1,0) | 0.9474 | 0.9684 | 0.9479 | 0.9476 | 41.4000 | 8.4000 |
| iris | R_v2 | 0.9526 | 0.9526 | 0.9530 | 0.9529 | 40.6000 | 9.8000 |
| iris | Original | 0.9316 | 0.9632 | 0.9321 | 0.9319 | 42.2000 | 10.2000 |
| wine | C4.5 | 0.9289 | 0.9156 | 0.9319 | 0.9287 | 9.8000 | 3.6000 |
| wine | O_soft(0,5) | 0.9333 | 0.9200 | 0.9330 | 0.9332 | 38.6000 | 8.4000 |
| wine | O_soft(1,0) | 0.9467 | 0.9333 | 0.9496 | 0.9466 | 41.4000 | 9.2000 |
| wine | R_soft(0,5) | 0.8711 | 0.8978 | 0.8678 | 0.8684 | 37.8000 | 8.4000 |
| wine | R_soft(1,0) | 0.8889 | 0.8933 | 0.8867 | 0.8880 | 38.6000 | 9.8000 |
| wine | R_soft perm(0,5) | 0.9067 | 0.9022 | 0.9081 | 0.9078 | 39.0000 | 8.0000 |
| wine | R_soft perm(1,0) | 0.9111 | 0.8978 | 0.9111 | 0.9115 | 39.4000 | 9.0000 |
| wine | R_v2 | 0.9022 | 0.8889 | 0.9011 | 0.9037 | 41.0000 | 9.6000 |
| wine | Original | 0.9289 | 0.9200 | 0.9274 | 0.9286 | 38.2000 | 9.2000 |

## Contrastes emparelhados (média por dataset; média entre datasets)

| contraste | métrica | breast_cancer | digits | iris | wine | média_datasets |
|---|---|---|---|---|---|---|
| O_soft(0,5) − Original | acc | 0.0000 | 0.0129 | 0.0105 | 0.0044 | 0.0070 |
| O_soft(0,5) − Original | fid | -0.0028 | 0.0107 | -0.0105 | 0.0000 | -0.0007 |
| O_soft(0,5) − Original | BA | 0.0000 | 0.0131 | 0.0107 | 0.0056 | 0.0073 |
| O_soft(0,5) − Original | F1m | -0.0000 | 0.0133 | 0.0099 | 0.0046 | 0.0070 |
| O_soft(0,5) − Original | nós | -0.8000 | 0.0000 | -0.4000 | 0.4000 | -0.2000 |
| O_soft(0,5) − Original | prof | 0.2000 | -0.4000 | -0.8000 | -0.8000 | -0.4500 |
| O_soft(1,0) − Original | acc | 0.0028 | 0.0156 | 0.0105 | 0.0178 | 0.0117 |
| O_soft(1,0) − Original | fid | 0.0056 | 0.0133 | -0.0105 | 0.0133 | 0.0054 |
| O_soft(1,0) − Original | BA | 0.0007 | 0.0160 | 0.0107 | 0.0222 | 0.0124 |
| O_soft(1,0) − Original | F1m | 0.0027 | 0.0170 | 0.0099 | 0.0180 | 0.0119 |
| O_soft(1,0) − Original | nós | -1.6000 | 5.6000 | -1.2000 | 3.2000 | 1.5000 |
| O_soft(1,0) − Original | prof | 0.4000 | -0.2000 | -0.6000 | 0.0000 | -0.1000 |
| R_soft(0,5) − O_soft(0,5) | acc | 0.0014 | -0.0107 | -0.0158 | -0.0622 | -0.0218 |
| R_soft(0,5) − O_soft(0,5) | fid | 0.0014 | -0.0116 | 0.0053 | -0.0222 | -0.0068 |
| R_soft(0,5) − O_soft(0,5) | BA | 0.0027 | -0.0107 | -0.0154 | -0.0652 | -0.0222 |
| R_soft(0,5) − O_soft(0,5) | F1m | 0.0017 | -0.0106 | -0.0151 | -0.0648 | -0.0222 |
| R_soft(0,5) − O_soft(0,5) | nós | -2.0000 | -2.4000 | -1.6000 | -0.8000 | -1.7000 |
| R_soft(0,5) − O_soft(0,5) | prof | 1.0000 | 0.0000 | 0.6000 | 0.0000 | 0.4000 |
| R_soft(1,0) − O_soft(1,0) | acc | -0.0000 | -0.0164 | -0.0053 | -0.0578 | -0.0199 |
| R_soft(1,0) − O_soft(1,0) | fid | -0.0168 | -0.0169 | 0.0053 | -0.0400 | -0.0171 |
| R_soft(1,0) − O_soft(1,0) | BA | 0.0016 | -0.0165 | -0.0051 | -0.0630 | -0.0208 |
| R_soft(1,0) − O_soft(1,0) | F1m | 0.0000 | -0.0176 | -0.0047 | -0.0586 | -0.0202 |
| R_soft(1,0) − O_soft(1,0) | nós | -1.2000 | -4.0000 | -2.0000 | -2.8000 | -2.5000 |
| R_soft(1,0) − O_soft(1,0) | prof | 0.0000 | 0.0000 | -0.8000 | 0.6000 | -0.0500 |
| R_soft(0,5) − perm(0,5) | acc | -0.0210 | 0.0049 | -0.0211 | -0.0356 | -0.0182 |
| R_soft(0,5) − perm(0,5) | fid | 0.0014 | 0.0071 | -0.0105 | -0.0044 | -0.0016 |
| R_soft(0,5) − perm(0,5) | BA | -0.0205 | 0.0049 | -0.0205 | -0.0404 | -0.0191 |
| R_soft(0,5) − perm(0,5) | F1m | -0.0221 | 0.0050 | -0.0208 | -0.0394 | -0.0193 |
| R_soft(0,5) − perm(0,5) | nós | 0.8000 | -4.8000 | -0.4000 | -1.2000 | -1.4000 |
| R_soft(0,5) − perm(0,5) | prof | -0.4000 | -0.4000 | 1.2000 | 0.4000 | 0.2000 |
| R_soft(1,0) − perm(1,0) | acc | 0.0014 | 0.0062 | -0.0105 | -0.0222 | -0.0063 |
| R_soft(1,0) − perm(1,0) | fid | 0.0014 | 0.0036 | -0.0105 | -0.0044 | -0.0025 |
| R_soft(1,0) − perm(1,0) | BA | -0.0004 | 0.0064 | -0.0103 | -0.0244 | -0.0072 |
| R_soft(1,0) − perm(1,0) | F1m | 0.0011 | 0.0057 | -0.0104 | -0.0235 | -0.0068 |
| R_soft(1,0) − perm(1,0) | nós | 2.4000 | 1.2000 | -2.4000 | -0.8000 | 0.1000 |
| R_soft(1,0) − perm(1,0) | prof | 0.2000 | 0.2000 | 0.4000 | 0.8000 | 0.4000 |
| R_v2 − Original | acc | 0.0028 | 0.0009 | 0.0211 | -0.0267 | -0.0005 |
| R_v2 − Original | fid | -0.0112 | -0.0000 | -0.0105 | -0.0311 | -0.0132 |
| R_v2 − Original | BA | 0.0022 | 0.0011 | 0.0209 | -0.0263 | -0.0005 |
| R_v2 − Original | F1m | 0.0028 | 0.0016 | 0.0209 | -0.0249 | 0.0001 |
| R_v2 − Original | nós | -1.6000 | 3.6000 | -1.6000 | 2.8000 | 0.8000 |
| R_v2 − Original | prof | 0.8000 | -0.2000 | -0.4000 | 0.4000 | 0.1500 |
| Original − C4.5 | acc | 0.0028 | -0.0302 | -0.0263 | -0.0000 | -0.0134 |
| Original − C4.5 | fid | 0.0140 | -0.0204 | -0.0053 | 0.0044 | -0.0018 |
| Original − C4.5 | BA | 0.0084 | -0.0307 | -0.0261 | -0.0044 | -0.0132 |
| Original − C4.5 | F1m | 0.0039 | -0.0321 | -0.0261 | -0.0001 | -0.0136 |
| Original − C4.5 | nós | 15.2000 | 62.4000 | 33.6000 | 28.4000 | 34.9000 |
| Original − C4.5 | prof | 1.4000 | -2.8000 | 6.4000 | 5.6000 | 2.6500 |
| O_soft(0,5) − C4.5 | acc | 0.0028 | -0.0173 | -0.0158 | 0.0044 | -0.0065 |
| O_soft(0,5) − C4.5 | fid | 0.0112 | -0.0098 | -0.0158 | 0.0044 | -0.0025 |
| O_soft(0,5) − C4.5 | BA | 0.0084 | -0.0176 | -0.0154 | 0.0011 | -0.0059 |
| O_soft(0,5) − C4.5 | F1m | 0.0039 | -0.0188 | -0.0161 | 0.0045 | -0.0066 |
| O_soft(0,5) − C4.5 | nós | 14.4000 | 62.4000 | 33.2000 | 28.8000 | 34.7000 |
| O_soft(0,5) − C4.5 | prof | 1.6000 | -3.2000 | 5.6000 | 4.8000 | 2.2000 |
| O_soft(1,0) − C4.5 | acc | 0.0056 | -0.0147 | -0.0158 | 0.0178 | -0.0018 |
| O_soft(1,0) − C4.5 | fid | 0.0196 | -0.0071 | -0.0158 | 0.0178 | 0.0036 |
| O_soft(1,0) − C4.5 | BA | 0.0091 | -0.0147 | -0.0154 | 0.0178 | -0.0008 |
| O_soft(1,0) − C4.5 | F1m | 0.0066 | -0.0151 | -0.0161 | 0.0178 | -0.0017 |
| O_soft(1,0) − C4.5 | nós | 13.6000 | 68.0000 | 32.4000 | 31.6000 | 36.4000 |
| O_soft(1,0) − C4.5 | prof | 1.8000 | -3.0000 | 5.8000 | 5.6000 | 2.5500 |
| R_v2 − C4.5 | acc | 0.0056 | -0.0293 | -0.0053 | -0.0267 | -0.0139 |
| R_v2 − C4.5 | fid | 0.0028 | -0.0204 | -0.0158 | -0.0267 | -0.0150 |
| R_v2 − C4.5 | BA | 0.0106 | -0.0296 | -0.0051 | -0.0307 | -0.0137 |
| R_v2 − C4.5 | F1m | 0.0067 | -0.0305 | -0.0051 | -0.0250 | -0.0135 |
| R_v2 − C4.5 | nós | 13.6000 | 66.0000 | 32.0000 | 31.2000 | 35.7000 |
| R_v2 − C4.5 | prof | 2.2000 | -3.0000 | 6.0000 | 6.0000 | 2.8000 |
| R_soft(0,5) − C4.5 | acc | 0.0042 | -0.0280 | -0.0316 | -0.0578 | -0.0283 |
| R_soft(0,5) − C4.5 | fid | 0.0126 | -0.0213 | -0.0105 | -0.0178 | -0.0093 |
| R_soft(0,5) − C4.5 | BA | 0.0111 | -0.0284 | -0.0308 | -0.0641 | -0.0280 |
| R_soft(0,5) − C4.5 | F1m | 0.0056 | -0.0293 | -0.0312 | -0.0603 | -0.0288 |
| R_soft(0,5) − C4.5 | nós | 12.4000 | 60.0000 | 31.6000 | 28.0000 | 33.0000 |
| R_soft(0,5) − C4.5 | prof | 2.6000 | -3.2000 | 6.2000 | 4.8000 | 2.6000 |
| R_soft(1,0) − C4.5 | acc | 0.0056 | -0.0311 | -0.0211 | -0.0400 | -0.0216 |
| R_soft(1,0) − C4.5 | fid | 0.0028 | -0.0240 | -0.0105 | -0.0222 | -0.0135 |
| R_soft(1,0) − C4.5 | BA | 0.0106 | -0.0313 | -0.0205 | -0.0452 | -0.0216 |
| R_soft(1,0) − C4.5 | F1m | 0.0066 | -0.0327 | -0.0209 | -0.0407 | -0.0219 |
| R_soft(1,0) − C4.5 | nós | 12.4000 | 64.0000 | 30.4000 | 28.8000 | 33.9000 |
| R_soft(1,0) − C4.5 | prof | 1.8000 | -3.0000 | 5.0000 | 6.2000 | 2.5000 |
| R_soft perm(0,5) − C4.5 | acc | 0.0252 | -0.0329 | -0.0105 | -0.0222 | -0.0101 |
| R_soft perm(0,5) − C4.5 | fid | 0.0112 | -0.0284 | 0.0000 | -0.0133 | -0.0076 |
| R_soft perm(0,5) − C4.5 | BA | 0.0316 | -0.0333 | -0.0103 | -0.0237 | -0.0089 |
| R_soft perm(0,5) − C4.5 | F1m | 0.0277 | -0.0343 | -0.0105 | -0.0209 | -0.0095 |
| R_soft perm(0,5) − C4.5 | nós | 11.6000 | 64.8000 | 32.0000 | 29.2000 | 34.4000 |
| R_soft perm(0,5) − C4.5 | prof | 3.0000 | -2.8000 | 5.0000 | 4.4000 | 2.4000 |
| R_soft perm(1,0) − C4.5 | acc | 0.0042 | -0.0373 | -0.0105 | -0.0178 | -0.0154 |
| R_soft perm(1,0) − C4.5 | fid | 0.0014 | -0.0276 | 0.0000 | -0.0178 | -0.0110 |
| R_soft perm(1,0) − C4.5 | BA | 0.0111 | -0.0376 | -0.0103 | -0.0207 | -0.0144 |
| R_soft perm(1,0) − C4.5 | F1m | 0.0056 | -0.0384 | -0.0105 | -0.0172 | -0.0151 |
| R_soft perm(1,0) − C4.5 | nós | 10.0000 | 62.8000 | 32.8000 | 29.6000 | 33.8000 |
| R_soft perm(1,0) − C4.5 | prof | 1.6000 | -3.2000 | 4.6000 | 5.4000 | 2.1000 |

## Porta contra λ = 0 (decisão por unidade)

| dataset | seed | arm | gate_use_lambda0 | gate_queries |
|---|---|---|---|---|
| breast_cancer | 11 | r_soft_e05 | True | 89594.0000 |
| breast_cancer | 11 | r_soft_e10 | False | 90672.0000 |
| breast_cancer | 11 | r_soft_perm_e05 | False | 87657.0000 |
| breast_cancer | 11 | r_soft_perm_e10 | True | 88229.0000 |
| breast_cancer | 123 | r_soft_e05 | False | 90103.0000 |
| breast_cancer | 123 | r_soft_e10 | True | 89829.0000 |
| breast_cancer | 123 | r_soft_perm_e05 | True | 91984.0000 |
| breast_cancer | 123 | r_soft_perm_e10 | False | 90909.0000 |
| breast_cancer | 2024 | r_soft_e05 | True | 179505.0000 |
| breast_cancer | 2024 | r_soft_e10 | False | 179206.0000 |
| breast_cancer | 2024 | r_soft_perm_e05 | False | 180344.0000 |
| breast_cancer | 2024 | r_soft_perm_e10 | True | 182099.0000 |
| breast_cancer | 42 | r_soft_e05 | False | 90466.0000 |
| breast_cancer | 42 | r_soft_e10 | False | 90583.0000 |
| breast_cancer | 42 | r_soft_perm_e05 | True | 91590.0000 |
| breast_cancer | 42 | r_soft_perm_e10 | False | 90037.0000 |
| breast_cancer | 7 | r_soft_e05 | False | 90572.0000 |
| breast_cancer | 7 | r_soft_e10 | False | 91145.0000 |
| breast_cancer | 7 | r_soft_perm_e05 | False | 92216.0000 |
| breast_cancer | 7 | r_soft_perm_e10 | False | 92368.0000 |
| digits | 11 | r_soft_e05 | False | 998060.0000 |
| digits | 11 | r_soft_e10 | True | 996892.0000 |
| digits | 11 | r_soft_perm_e05 | True | 1004068.0000 |
| digits | 11 | r_soft_perm_e10 | False | 993612.0000 |
| digits | 123 | r_soft_e05 | False | 1505922.0000 |
| digits | 123 | r_soft_e10 | False | 1509174.0000 |
| digits | 123 | r_soft_perm_e05 | False | 1502873.0000 |
| digits | 123 | r_soft_perm_e10 | False | 1496557.0000 |
| digits | 2024 | r_soft_e05 | True | 987511.0000 |
| digits | 2024 | r_soft_e10 | True | 989759.0000 |
| digits | 2024 | r_soft_perm_e05 | True | 994098.0000 |
| digits | 2024 | r_soft_perm_e10 | True | 992055.0000 |
| digits | 42 | r_soft_e05 | True | 988872.0000 |
| digits | 42 | r_soft_e10 | True | 993905.0000 |
| digits | 42 | r_soft_perm_e05 | True | 998550.0000 |
| digits | 42 | r_soft_perm_e10 | False | 994497.0000 |
| digits | 7 | r_soft_e05 | True | 996687.0000 |
| digits | 7 | r_soft_e10 | True | 995758.0000 |
| digits | 7 | r_soft_perm_e05 | True | 1005545.0000 |
| digits | 7 | r_soft_perm_e10 | True | 996534.0000 |
| iris | 11 | r_soft_e05 | True | 61061.0000 |
| iris | 11 | r_soft_e10 | False | 60212.0000 |
| iris | 11 | r_soft_perm_e05 | True | 57647.0000 |
| iris | 11 | r_soft_perm_e10 | True | 57854.0000 |
| iris | 123 | r_soft_e05 | True | 57860.0000 |
| iris | 123 | r_soft_e10 | True | 58790.0000 |
| iris | 123 | r_soft_perm_e05 | True | 57536.0000 |
| iris | 123 | r_soft_perm_e10 | True | 58896.0000 |
| iris | 2024 | r_soft_e05 | False | 119843.0000 |
| iris | 2024 | r_soft_e10 | False | 118254.0000 |
| iris | 2024 | r_soft_perm_e05 | False | 120896.0000 |
| iris | 2024 | r_soft_perm_e10 | False | 118593.0000 |
| iris | 42 | r_soft_e05 | False | 28804.0000 |
| iris | 42 | r_soft_e10 | False | 28575.0000 |
| iris | 42 | r_soft_perm_e05 | True | 28325.0000 |
| iris | 42 | r_soft_perm_e10 | False | 29368.0000 |
| iris | 7 | r_soft_e05 | True | 61030.0000 |
| iris | 7 | r_soft_e10 | True | 59242.0000 |
| iris | 7 | r_soft_perm_e05 | True | 59938.0000 |
| iris | 7 | r_soft_perm_e10 | True | 59318.0000 |
| wine | 11 | r_soft_e05 | True | 34550.0000 |
| wine | 11 | r_soft_e10 | False | 35232.0000 |
| wine | 11 | r_soft_perm_e05 | True | 35071.0000 |
| wine | 11 | r_soft_perm_e10 | False | 34846.0000 |
| wine | 123 | r_soft_e05 | False | 36143.0000 |
| wine | 123 | r_soft_e10 | True | 34363.0000 |
| wine | 123 | r_soft_perm_e05 | False | 35350.0000 |
| wine | 123 | r_soft_perm_e10 | True | 35574.0000 |
| wine | 2024 | r_soft_e05 | False | 138285.0000 |
| wine | 2024 | r_soft_e10 | False | 137892.0000 |
| wine | 2024 | r_soft_perm_e05 | False | 138234.0000 |
| wine | 2024 | r_soft_perm_e10 | False | 137623.0000 |
| wine | 42 | r_soft_e05 | True | 69150.0000 |
| wine | 42 | r_soft_e10 | True | 68101.0000 |
| wine | 42 | r_soft_perm_e05 | True | 67522.0000 |
| wine | 42 | r_soft_perm_e10 | True | 69852.0000 |
| wine | 7 | r_soft_e05 | False | 34313.0000 |
| wine | 7 | r_soft_e10 | False | 34495.0000 |
| wine | 7 | r_soft_perm_e05 | False | 34126.0000 |
| wine | 7 | r_soft_perm_e10 | False | 33727.0000 |

## Hierarquia conjunta por unidade (R_soft vs O_soft vs C4.5)

| dataset | seed | eta0 | nivel1_R_soft_vs_O_soft | nivel2_cadeia |
|---|---|---|---|---|
| breast_cancer | 7 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| breast_cancer | 7 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| breast_cancer | 11 | e05 | NO_GAIN | NOT_SATISFIED |
| breast_cancer | 11 | e10 | NO_GAIN | NOT_SATISFIED |
| breast_cancer | 42 | e05 | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |
| breast_cancer | 42 | e10 | TRADEOFF | TRADEOFF |
| breast_cancer | 123 | e05 | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |
| breast_cancer | 123 | e10 | TRADEOFF | HIERARCHY_INFEASIBLE |
| breast_cancer | 2024 | e05 | NO_GAIN | NOT_SATISFIED |
| breast_cancer | 2024 | e10 | NO_GAIN | NOT_SATISFIED |
| digits | 7 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 7 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 11 | e05 | NO_GAIN | NOT_SATISFIED |
| digits | 11 | e10 | NO_GAIN | NOT_SATISFIED |
| digits | 42 | e05 | ONTOLOGICAL_JOINT_GAIN | JOINT_HIERARCHY_SATISFIED |
| digits | 42 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 123 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 123 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| digits | 2024 | e05 | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |
| digits | 2024 | e10 | ONTOLOGICAL_JOINT_GAIN | HIERARCHY_INFEASIBLE |
| iris | 7 | e05 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 7 | e10 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 11 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| iris | 11 | e10 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 42 | e05 | TRADEOFF | HIERARCHY_INFEASIBLE |
| iris | 42 | e10 | TRADEOFF | HIERARCHY_INFEASIBLE |
| iris | 123 | e05 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 123 | e10 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 2024 | e05 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| iris | 2024 | e10 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 7 | e05 | EQUIVALENT | HIERARCHY_INFEASIBLE |
| wine | 7 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| wine | 11 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| wine | 11 | e10 | NO_GAIN | NOT_SATISFIED |
| wine | 42 | e05 | NO_GAIN | HIERARCHY_INFEASIBLE |
| wine | 42 | e10 | NO_GAIN | HIERARCHY_INFEASIBLE |
| wine | 123 | e05 | NO_GAIN | NOT_SATISFIED |
| wine | 123 | e10 | TRADEOFF | TRADEOFF |
| wine | 2024 | e05 | NO_GAIN | NOT_SATISFIED |
| wine | 2024 | e10 | TRADEOFF | TRADEOFF |

## Leitura pré-registada

- η₀=0,5: camada suave útil = NÃO (Δacc=+0.0070, Δfid=-0.0007); ganho ontológico observado = NÃO (vs O_soft Δacc=-0.0218, Δfid=-0.0068; vs perm Δacc=-0.0182, Δfid=-0.0016) — observed_only (DEV)
- η₀=1,0: camada suave útil = SIM (Δacc=+0.0117, Δfid=+0.0054); ganho ontológico observado = NÃO (vs O_soft Δacc=-0.0199, Δfid=-0.0171; vs perm Δacc=-0.0063, Δfid=-0.0025) — observed_only (DEV)
