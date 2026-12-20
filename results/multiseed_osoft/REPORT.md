# Multi-seed η₀ × LL (Oracle O2) — relatório reconstruído só dos brutos (observed_only, DEV)

Execuções completas: 80 de 80. Integridade dos brutos (UNIT_SHA256): OK.

Unidade de inferência = configuração/dataset (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); sinais = unidades com média < 0 / > 0 / = 0. Valores em pp.

## todas as execuções

| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| r1:1 | DS05_acc | +0.00 | [-1.27; +1.47] | 2/2/0 | 4 |
| r1:1 | DS05_fid | +0.93 | [-0.60; +3.20] | 1/3/0 | 4 |
| r1:1 | DS1_acc | +0.25 | [-1.05; +1.30] | 1/3/0 | 4 |
| r1:1 | DS1_fid | +0.55 | [-1.58; +3.03] | 1/3/0 | 4 |
| r1:1 | DSLL1TO_acc | +1.88 | [-0.10; +4.68] | 1/3/0 | 4 |
| r1:1 | DSLL1TO_fid | +2.28 | [-0.60; +6.18] | 1/3/0 | 4 |
| r1:1 | DASTO_acc | +1.88 | [-0.10; +4.68] | 1/3/0 | 4 |
| r1:1 | DASTO_fid | +2.28 | [-0.60; +6.18] | 1/3/0 | 4 |
| r4:1 | DS05_acc | +0.75 | [-0.17; +2.22] | 2/2/0 | 4 |
| r4:1 | DS05_fid | +1.03 | [+0.70; +1.37] | 0/4/0 | 4 |
| r4:1 | DS1_acc | +0.25 | [-0.27; +0.80] | 2/2/0 | 4 |
| r4:1 | DS1_fid | -0.00 | [-0.73; +0.70] | 2/2/0 | 4 |
| r4:1 | DSLL1TO_acc | +0.25 | [-0.27; +0.80] | 2/2/0 | 4 |
| r4:1 | DSLL1TO_fid | -0.00 | [-0.73; +0.70] | 2/2/0 | 4 |
| r4:1 | DASTO_acc | +0.25 | [-0.27; +0.80] | 2/2/0 | 4 |
| r4:1 | DASTO_fid | -0.00 | [-0.73; +0.70] | 2/2/0 | 4 |
| r9:1 | DS05_acc | +0.38 | [-0.40; +1.17] | 1/3/0 | 4 |
| r9:1 | DS05_fid | +0.20 | [-0.27; +0.67] | 2/2/0 | 4 |
| r9:1 | DS1_acc | -0.55 | [-1.48; +0.30] | 2/2/0 | 4 |
| r9:1 | DS1_fid | -0.17 | [-0.40; +0.25] | 3/1/0 | 4 |
| r9:1 | DSLL1TO_acc | -0.55 | [-1.48; +0.30] | 2/2/0 | 4 |
| r9:1 | DSLL1TO_fid | -0.17 | [-0.40; +0.25] | 3/1/0 | 4 |
| r9:1 | DASTO_acc | -0.55 | [-1.48; +0.30] | 2/2/0 | 4 |
| r9:1 | DASTO_fid | -0.17 | [-0.40; +0.25] | 3/1/0 | 4 |
| real | DS05_acc | +0.82 | [-0.21; +2.03] | 1/3/0 | 4 |
| real | DS05_fid | +0.08 | [-0.56; +0.67] | 1/3/0 | 4 |
| real | DS1_acc | +0.32 | [-0.30; +1.00] | 2/2/0 | 4 |
| real | DS1_fid | -0.35 | [-0.90; +0.36] | 3/1/0 | 4 |
| real | DSLL1TO_acc | -0.18 | [-0.54; +0.20] | 3/1/0 | 4 |
| real | DSLL1TO_fid | -0.37 | [-0.98; +0.18] | 2/2/0 | 4 |
| real | DASTO_acc | -0.12 | [-0.39; +0.08] | 2/1/1 | 4 |
| real | DASTO_fid | -0.45 | [-1.31; +0.25] | 2/2/0 | 4 |
| sintético (todos) | DS05_acc | +0.38 | [-0.33; +1.15] | 5/7/0 | 12 |
| sintético (todos) | DS05_fid | +0.72 | [+0.12; +1.50] | 3/9/0 | 12 |
| sintético (todos) | DS1_acc | -0.02 | [-0.62; +0.52] | 5/7/0 | 12 |
| sintético (todos) | DS1_fid | +0.13 | [-0.58; +0.98] | 6/6/0 | 12 |
| sintético (todos) | DSLL1TO_acc | +0.53 | [-0.38; +1.68] | 5/7/0 | 12 |
| sintético (todos) | DSLL1TO_fid | +0.71 | [-0.33; +2.19] | 6/6/0 | 12 |
| sintético (todos) | DASTO_acc | +0.53 | [-0.38; +1.68] | 5/7/0 | 12 |
| sintético (todos) | DASTO_fid | +0.71 | [-0.33; +2.19] | 6/6/0 | 12 |

### D_LL (só execuções com LL ativas)

| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| r1:1 | DLL05_acc | +0.75 | [-0.60; +2.25] | 1/3/0 | 4 |
| r1:1 | DLL05_fid | +0.50 | [-0.22; +1.07] | 1/3/0 | 4 |
| r1:1 | DLL1_acc | +1.63 | [+0.35; +3.55] | 0/4/0 | 4 |
| r1:1 | DLL1_fid | +1.73 | [+0.70; +3.20] | 0/4/0 | 4 |
| r4:1 | DLL05_acc | — | — | — | 0 |
| r4:1 | DLL05_fid | — | — | — | 0 |
| r4:1 | DLL1_acc | — | — | — | 0 |
| r4:1 | DLL1_fid | — | — | — | 0 |
| r9:1 | DLL05_acc | — | — | — | 0 |
| r9:1 | DLL05_fid | — | — | — | 0 |
| r9:1 | DLL1_acc | — | — | — | 0 |
| r9:1 | DLL1_fid | — | — | — | 0 |
| real | DLL05_acc | -0.10 | [-0.49; +0.52] | 3/1/0 | 4 |
| real | DLL05_fid | +0.30 | [-0.36; +0.98] | 2/2/0 | 4 |
| real | DLL1_acc | -0.50 | [-0.80; -0.14] | 3/1/0 | 4 |
| real | DLL1_fid | -0.03 | [-0.73; +0.68] | 2/2/0 | 4 |
| sintético (todos) | DLL05_acc | +0.75 | [-0.60; +2.25] | 1/3/0 | 4 |
| sintético (todos) | DLL05_fid | +0.50 | [-0.22; +1.07] | 1/3/0 | 4 |
| sintético (todos) | DLL1_acc | +1.63 | [+0.35; +3.55] | 0/4/0 | 4 |
| sintético (todos) | DLL1_fid | +1.73 | [+0.70; +3.20] | 0/4/0 | 4 |

Controlo: execuções com LL desligadas por E5 (η₀ = 1): 40; |D_LL| máximo = 0.0000 pp (esperado 0).

### Efeito de seleção (O_soft+LL − TO, por execução)

| condição | n | Δacc | Δfid |
|---|---|---|---|
| TO > C4.5 | 44 | -0.92 | -0.58 |
| TO ≤ C4.5 | 36 | +1.90 | +1.68 |
| todas | 80 | +0.35 | +0.44 |

### Porta D1 e hierarquia (R = AS-TREPAN v3.4.3)

| bloco | execuções | não elegível | rejeitada | aceite | estados da hierarquia |
|---|---|---|---|---|---|
| r1:1 | 20 | 18 | 2 | 0 | HIERARCHY_INFEASIBLE 10, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 3 |
| r4:1 | 20 | 16 | 4 | 0 | HIERARCHY_INFEASIBLE 9, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 5, TRADEOFF 1 |
| r9:1 | 20 | 15 | 5 | 0 | HIERARCHY_INFEASIBLE 6, JOINT_HIERARCHY_SATISFIED 6, NOT_SATISFIED 5, TRADEOFF 3 |
| real | 20 | 5 | 10 | 5 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 7, TRADEOFF 1 |

## sem as execuções já vistas

| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| r1:1 | DS05_acc | -0.04 | [-1.92; +1.50] | 2/2/0 | 4 |
| r1:1 | DS05_fid | +1.19 | [-0.13; +3.38] | 1/2/1 | 4 |
| r1:1 | DS1_acc | +0.29 | [-0.75; +1.00] | 1/3/0 | 4 |
| r1:1 | DS1_fid | +0.33 | [-2.44; +2.90] | 1/3/0 | 4 |
| r1:1 | DSLL1TO_acc | +2.04 | [+0.31; +4.60] | 0/3/1 | 4 |
| r1:1 | DSLL1TO_fid | +1.90 | [-1.50; +5.77] | 1/3/0 | 4 |
| r1:1 | DASTO_acc | +2.04 | [+0.31; +4.60] | 0/3/1 | 4 |
| r1:1 | DASTO_fid | +1.90 | [-1.50; +5.77] | 1/3/0 | 4 |
| r4:1 | DS05_acc | +0.33 | [-0.73; +1.31] | 1/2/1 | 4 |
| r4:1 | DS05_fid | +0.71 | [-0.25; +1.67] | 2/2/0 | 4 |
| r4:1 | DS1_acc | -0.31 | [-1.75; +1.15] | 3/1/0 | 4 |
| r4:1 | DS1_fid | -0.56 | [-2.12; +1.00] | 2/2/0 | 4 |
| r4:1 | DSLL1TO_acc | -0.31 | [-1.75; +1.15] | 3/1/0 | 4 |
| r4:1 | DSLL1TO_fid | -0.56 | [-2.12; +1.00] | 2/2/0 | 4 |
| r4:1 | DASTO_acc | -0.31 | [-1.75; +1.15] | 3/1/0 | 4 |
| r4:1 | DASTO_fid | -0.56 | [-2.12; +1.00] | 2/2/0 | 4 |
| r9:1 | DS05_acc | +0.44 | [-0.33; +1.08] | 1/3/0 | 4 |
| r9:1 | DS05_fid | +0.33 | [+0.04; +0.77] | 0/3/1 | 4 |
| r9:1 | DS1_acc | -1.10 | [-2.83; +0.17] | 3/1/0 | 4 |
| r9:1 | DS1_fid | -0.52 | [-1.44; +0.42] | 3/1/0 | 4 |
| r9:1 | DSLL1TO_acc | -1.10 | [-2.83; +0.17] | 3/1/0 | 4 |
| r9:1 | DSLL1TO_fid | -0.52 | [-1.44; +0.42] | 3/1/0 | 4 |
| r9:1 | DASTO_acc | -1.10 | [-2.83; +0.17] | 3/1/0 | 4 |
| r9:1 | DASTO_fid | -0.52 | [-1.44; +0.42] | 3/1/0 | 4 |
| real | DS05_acc | +1.52 | [+0.09; +3.54] | 1/3/0 | 4 |
| real | DS05_fid | +0.81 | [-0.35; +2.22] | 1/3/0 | 4 |
| real | DS1_acc | +1.26 | [-0.12; +3.33] | 2/2/0 | 4 |
| real | DS1_fid | +0.60 | [-0.64; +2.16] | 2/2/0 | 4 |
| real | DSLL1TO_acc | +0.46 | [-0.50; +2.11] | 3/1/0 | 4 |
| real | DSLL1TO_fid | +0.30 | [-0.37; +1.06] | 2/2/0 | 4 |
| real | DASTO_acc | +0.39 | [-0.39; +1.63] | 2/1/1 | 4 |
| real | DASTO_fid | +0.11 | [-0.37; +0.60] | 2/2/0 | 4 |
| sintético (todos) | DS05_acc | +0.24 | [-0.53; +0.94] | 4/7/1 | 12 |
| sintético (todos) | DS05_fid | +0.74 | [+0.12; +1.58] | 3/7/2 | 12 |
| sintético (todos) | DS1_acc | -0.38 | [-1.24; +0.40] | 7/5/0 | 12 |
| sintético (todos) | DS1_fid | -0.25 | [-1.26; +0.81] | 6/6/0 | 12 |
| sintético (todos) | DSLL1TO_acc | +0.21 | [-0.97; +1.50] | 6/5/1 | 12 |
| sintético (todos) | DSLL1TO_fid | +0.27 | [-0.99; +1.83] | 6/6/0 | 12 |
| sintético (todos) | DASTO_acc | +0.21 | [-0.97; +1.50] | 6/5/1 | 12 |
| sintético (todos) | DASTO_fid | +0.27 | [-0.99; +1.83] | 6/6/0 | 12 |

### D_LL (só execuções com LL ativas)

| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|
| r1:1 | DLL05_acc | +1.06 | [-0.42; +2.85] | 1/3/0 | 4 |
| r1:1 | DLL05_fid | +0.42 | [-0.77; +1.58] | 1/3/0 | 4 |
| r1:1 | DLL1_acc | +1.75 | [+0.38; +3.92] | 0/4/0 | 4 |
| r1:1 | DLL1_fid | +1.56 | [+0.73; +2.88] | 0/4/0 | 4 |
| r4:1 | DLL05_acc | — | — | — | 0 |
| r4:1 | DLL05_fid | — | — | — | 0 |
| r4:1 | DLL1_acc | — | — | — | 0 |
| r4:1 | DLL1_fid | — | — | — | 0 |
| r9:1 | DLL05_acc | — | — | — | 0 |
| r9:1 | DLL05_fid | — | — | — | 0 |
| r9:1 | DLL1_acc | — | — | — | 0 |
| r9:1 | DLL1_fid | — | — | — | 0 |
| real | DLL05_acc | -0.01 | [-0.49; +0.59] | 2/1/1 | 4 |
| real | DLL05_fid | +0.49 | [-0.22; +1.40] | 1/2/1 | 4 |
| real | DLL1_acc | -0.80 | [-1.24; -0.38] | 4/0/0 | 4 |
| real | DLL1_fid | -0.30 | [-1.22; +0.61] | 2/2/0 | 4 |
| sintético (todos) | DLL05_acc | +1.06 | [-0.42; +2.85] | 1/3/0 | 4 |
| sintético (todos) | DLL05_fid | +0.42 | [-0.77; +1.58] | 1/3/0 | 4 |
| sintético (todos) | DLL1_acc | +1.75 | [+0.38; +3.92] | 0/4/0 | 4 |
| sintético (todos) | DLL1_fid | +1.56 | [+0.73; +2.88] | 0/4/0 | 4 |

Controlo: execuções com LL desligadas por E5 (η₀ = 1): 32; |D_LL| máximo = 0.0000 pp (esperado 0).

### Efeito de seleção (O_soft+LL − TO, por execução)

| condição | n | Δacc | Δfid |
|---|---|---|---|
| TO > C4.5 | 34 | -0.86 | -0.44 |
| TO ≤ C4.5 | 28 | +1.56 | +1.09 |
| todas | 62 | +0.23 | +0.25 |

### Porta D1 e hierarquia (R = AS-TREPAN v3.4.3)

| bloco | execuções | não elegível | rejeitada | aceite | estados da hierarquia |
|---|---|---|---|---|---|
| r1:1 | 16 | 15 | 1 | 0 | HIERARCHY_INFEASIBLE 7, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 5, TRADEOFF 3 |
| r4:1 | 16 | 13 | 3 | 0 | HIERARCHY_INFEASIBLE 7, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 4 |
| r9:1 | 16 | 12 | 4 | 0 | HIERARCHY_INFEASIBLE 6, JOINT_HIERARCHY_SATISFIED 4, NOT_SATISFIED 3, TRADEOFF 3 |
| real | 14 | 5 | 5 | 4 | HIERARCHY_INFEASIBLE 8, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 4, TRADEOFF 1 |

