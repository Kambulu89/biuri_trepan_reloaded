# Campanha DEV 4.1-b — poda por validação + refinamento sobre O_gmm: relatório só dos brutos (observed_only, DEV)

Execuções: 60 de 60. Integridade dos brutos (UNIT_SHA256): OK.

Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); sinais −/+/0. Valores em pp (salvo razões). Trilha AS (não ontológica): nada se atribui à ontologia.

## Em H, contra a base O_gmm (braço − O_gmm)

| estrato | braço | quantidade | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|---|
| real | O_gmm+P | Δacc | -1.302 | [-1.972; -0.773] | 4/0/0 | 4 |
| real | O_gmm+P | Δfid | -1.473 | [-2.826; -0.713] | 4/0/0 | 4 |
| real | O_gmm+P | razão de nós | +0.464 | [+0.265; +0.677] | 0/4/0 | 4 |
| real | O_gmm+P+R | Δacc | -1.244 | [-2.017; -0.497] | 4/0/0 | 4 |
| real | O_gmm+P+R | Δfid | -1.152 | [-2.694; -0.093] | 3/0/1 | 4 |
| real | O_gmm+P+R | razão de nós | +0.488 | [+0.275; +0.704] | 0/4/0 | 4 |
| real | TO | Δacc | -1.610 | [-2.486; -0.918] | 4/0/0 | 4 |
| real | TO | Δfid | -2.189 | [-4.267; -0.212] | 3/1/0 | 4 |
| real | TO | razão de nós | +1.101 | [+0.958; +1.354] | 0/4/0 | 4 |
| r1:1 | O_gmm+P | Δacc | -0.689 | [-1.733; +0.311] | 2/2/0 | 4 |
| r1:1 | O_gmm+P | Δfid | -1.178 | [-3.044; -0.089] | 3/0/1 | 4 |
| r1:1 | O_gmm+P | razão de nós | +0.362 | [+0.248; +0.485] | 0/4/0 | 4 |
| r1:1 | O_gmm+P+R | Δacc | -0.667 | [-1.333; +0.133] | 3/1/0 | 4 |
| r1:1 | O_gmm+P+R | Δfid | -1.889 | [-4.133; +0.356] | 2/2/0 | 4 |
| r1:1 | O_gmm+P+R | razão de nós | +0.559 | [+0.437; +0.725] | 0/4/0 | 4 |
| r1:1 | TO | Δacc | -1.422 | [-2.889; +0.222] | 3/1/0 | 4 |
| r1:1 | TO | Δfid | +1.044 | [-0.978; +3.067] | 2/2/0 | 4 |
| r1:1 | TO | razão de nós | +0.997 | [+0.928; +1.078] | 0/4/0 | 4 |
| r4:1 | O_gmm+P | Δacc | +1.333 | [-0.133; +3.200] | 1/3/0 | 4 |
| r4:1 | O_gmm+P | Δfid | -0.644 | [-1.422; +0.667] | 3/1/0 | 4 |
| r4:1 | O_gmm+P | razão de nós | +0.318 | [+0.222; +0.409] | 0/4/0 | 4 |
| r4:1 | O_gmm+P+R | Δacc | +0.822 | [-0.489; +2.133] | 1/3/0 | 4 |
| r4:1 | O_gmm+P+R | Δfid | -1.289 | [-1.867; -0.667] | 4/0/0 | 4 |
| r4:1 | O_gmm+P+R | razão de nós | +0.414 | [+0.325; +0.492] | 0/4/0 | 4 |
| r4:1 | TO | Δacc | -0.044 | [-1.000; +0.911] | 2/2/0 | 4 |
| r4:1 | TO | Δfid | -0.356 | [-1.933; +0.800] | 2/2/0 | 4 |
| r4:1 | TO | razão de nós | +1.062 | [+0.951; +1.172] | 0/4/0 | 4 |

| estrato | B1 (O_gmm+P: razão de nós, IC sup. < 1) | B2 (O_gmm+P: LCB Δacc e Δfid > −1 pp) | B3 (O_gmm+P+R: LCB Δfid > 0 e média Δacc ≥ 0) |
|---|---|---|---|
| real | suportada | não suportada | não suportada |
| r1:1 | suportada | não suportada | não suportada |
| r4:1 | suportada | não suportada | não suportada |

## Custo (razão de tempo dos ajustes em T₁, braço / O_gmm; mediana)

| estrato | O_gmm+P | O_gmm+P+R |
|---|---|---|
| real | 2.1× | 3.1× |
| r1:1 | 1.9× | 2.8× |
| r4:1 | 2.0× | 2.9× |

## Teste (descritivo; nunca usado em escolhas)

| estrato | braço | acc | fid | nós | estados |
|---|---|---|---|---|---|
| real | TO | 91.13 | 91.87 | 76.3 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 |
| real | O_gmm | 92.48 | 92.32 | 78.6 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 7, TRADEOFF 1 |
| real | O_gmm+P | 91.86 | 91.11 | 55.6 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 7, TRADEOFF 2 |
| real | O_gmm+P+R | 91.78 | 91.42 | 60.1 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 6, TRADEOFF 3 |
| r1:1 | TO | 65.02 | 68.23 | 38.3 | HIERARCHY_INFEASIBLE 16, NOT_SATISFIED 4 |
| r1:1 | O_gmm | 66.62 | 68.30 | 37.1 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 1, TRADEOFF 1 |
| r1:1 | O_gmm+P | 66.00 | 67.93 | 19.4 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 |
| r1:1 | O_gmm+P+R | 65.40 | 68.12 | 22.0 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 2, TRADEOFF 1 |
| r4:1 | TO | 76.27 | 80.00 | 37.9 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 |
| r4:1 | O_gmm | 76.15 | 79.87 | 36.6 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 3, TRADEOFF 3 |
| r4:1 | O_gmm+P | 76.23 | 79.78 | 14.4 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 |
| r4:1 | O_gmm+P+R | 76.40 | 80.23 | 14.0 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 4, TRADEOFF 2 |
