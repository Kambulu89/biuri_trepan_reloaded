# Campanha DEV 4.1-a — amostragem na variedade (1a): relatório reconstruído só dos brutos (observed_only, DEV)

Execuções: 60 de 60. Integridade dos brutos (UNIT_SHA256): OK.

Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); sinais −/+/0 por unidade. Valores em pp (salvo razões). Trilha AS (não ontológica): nada se atribui à ontologia.

## Q1 — razão de distância das consultas (D_x − D_TO; < 0 = mais perto dos dados reais)

| estrato | braço | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| real | O_cop | -0.436 | [-0.716; -0.172] | 4/0/0 | 4 |
| real | O_gmm | -0.756 | [-1.197; -0.344] | 4/0/0 | 4 |
| r1:1 | O_cop | -0.137 | [-0.141; -0.131] | 4/0/0 | 4 |
| r1:1 | O_gmm | -0.268 | [-0.269; -0.266] | 4/0/0 | 4 |
| r4:1 | O_cop | -0.141 | [-0.152; -0.132] | 4/0/0 | 4 |
| r4:1 | O_gmm | -0.269 | [-0.275; -0.264] | 4/0/0 | 4 |

| estrato | D médio TO | D médio O_cop | D médio O_gmm |
|---|---|---|---|
| real | 2.01 | 1.57 | 1.25 |
| r1:1 | 1.23 | 1.10 | 0.97 |
| r4:1 | 1.24 | 1.10 | 0.98 |

| estrato | braço | Q1 |
|---|---|---|
| real | O_cop | suportada |
| real | O_gmm | suportada |
| r1:1 | O_cop | suportada |
| r1:1 | O_gmm | suportada |
| r4:1 | O_cop | suportada |
| r4:1 | O_gmm | suportada |

## Q2 — em H, braços fixos (O_x − TO)

| estrato | braço | métrica | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|---|
| real | O_cop | acc | +0.677 | [+0.038; +1.427] | 1/3/0 | 4 |
| real | O_cop | fid | +0.544 | [+0.134; +0.848] | 1/3/0 | 4 |
| real | O_gmm | acc | +1.610 | [+0.918; +2.486] | 0/4/0 | 4 |
| real | O_gmm | fid | +2.189 | [+0.212; +4.267] | 1/3/0 | 4 |
| r1:1 | O_cop | acc | +2.600 | [+0.844; +4.422] | 0/3/1 | 4 |
| r1:1 | O_cop | fid | +0.467 | [-1.467; +2.400] | 2/2/0 | 4 |
| r1:1 | O_gmm | acc | +1.422 | [-0.222; +2.889] | 1/3/0 | 4 |
| r1:1 | O_gmm | fid | -1.044 | [-3.067; +0.978] | 2/2/0 | 4 |
| r4:1 | O_cop | acc | +0.600 | [-0.222; +1.422] | 1/3/0 | 4 |
| r4:1 | O_cop | fid | +2.378 | [-0.533; +4.644] | 1/3/0 | 4 |
| r4:1 | O_gmm | acc | +0.044 | [-0.911; +1.000] | 2/2/0 | 4 |
| r4:1 | O_gmm | fid | +0.356 | [-0.800; +1.933] | 2/2/0 | 4 |

| estrato | braço | Q2 (LCB fid > 0 e média Δacc ≥ 0) |
|---|---|---|
| real | O_cop | suportada |
| real | O_gmm | suportada |
| r1:1 | O_cop | não suportada |
| r1:1 | O_gmm | não suportada |
| r4:1 | O_cop | não suportada |
| r4:1 | O_gmm | não suportada |

## O_sel41 (C1) — escolhas em H e Q3 no teste (descritivo: O_sel41 − TO)

| estrato | escolhas (TO / O_cop / O_gmm) |
|---|---|
| real | 17 / 0 / 3 |
| r1:1 | 20 / 0 / 0 |
| r4:1 | 18 / 1 / 1 |

| estrato | métrica | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| real | acc | -0.105 | [-0.315; +0.000] | 1/0/3 | 4 |
| real | fid | -0.327 | [-0.667; +0.000] | 2/0/2 | 4 |
| r1:1 | acc | +0.000 | [+0.000; +0.000] | 0/0/4 | 4 |
| r1:1 | fid | +0.000 | [+0.000; +0.000] | 0/0/4 | 4 |
| r4:1 | acc | -0.017 | [-0.150; +0.100] | 1/1/2 | 4 |
| r4:1 | fid | -0.067 | [-0.350; +0.150] | 1/1/2 | 4 |

**Q3:** médias de Δacc e Δfid ≥ 0 em todos os estratos: não.

## Q4 — custo (razão de tempo dos ajustes em T₁, O_x / TO) e recurso marginal

| estrato | braço | razão de tempo (mediana) | linhas de recurso marginal (total) |
|---|---|---|---|
| real | O_cop | 5.9× | 1112 |
| real | O_gmm | 3.2× | 966 |
| r1:1 | O_cop | 1.7× | 0 |
| r1:1 | O_gmm | 2.4× | 0 |
| r4:1 | O_cop | 2.0× | 0 |
| r4:1 | O_gmm | 2.6× | 0 |

## Teste (descritivo; nunca usado em escolhas): accuracy, fidelidade, nós e estado da hierarquia (`evaluate_global`)

| estrato | braço | acc | fid | nós | estados |
|---|---|---|---|---|---|
| real | TO | 91.13 | 91.87 | 76.3 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 |
| real | O_cop | 92.04 | 91.12 | 79.6 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 |
| real | O_gmm | 92.48 | 92.32 | 78.6 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 7, TRADEOFF 1 |
| real | O_sel41 | 91.03 | 91.54 | 76.5 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 |
| r1:1 | TO | 65.02 | 68.23 | 38.3 | HIERARCHY_INFEASIBLE 16, NOT_SATISFIED 4 |
| r1:1 | O_cop | 66.22 | 69.43 | 37.9 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 1, TRADEOFF 1 |
| r1:1 | O_gmm | 66.62 | 68.30 | 37.1 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 1, TRADEOFF 1 |
| r1:1 | O_sel41 | 65.02 | 68.23 | 38.3 | HIERARCHY_INFEASIBLE 16, NOT_SATISFIED 4 |
| r4:1 | TO | 76.27 | 80.00 | 37.9 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 |
| r4:1 | O_cop | 77.05 | 80.48 | 39.3 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 4, TRADEOFF 3 |
| r4:1 | O_gmm | 76.15 | 79.87 | 36.6 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 3, TRADEOFF 3 |
| r4:1 | O_sel41 | 76.25 | 79.93 | 37.5 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 |
