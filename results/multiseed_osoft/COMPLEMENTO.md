## A4 por estrato: D_SLL por execução (Δacc/Δfid pp)
### todas
| estrato | TO>C4.5 n | Δacc | Δfid | TO≤C4.5 n | Δacc | Δfid | todas Δacc | Δfid |
|---|---|---|---|---|---|---|---|---|
| r1:1 | 10 | -1.10 | -1.77 | 10 | +4.87 | +6.33 | +1.88 | +2.28 |
| r4:1 | 11 | -0.48 | -0.33 | 9 | +1.15 | +0.41 | +0.25 | -0.00 |
| r9:1 | 14 | -0.43 | +0.21 | 6 | -0.83 | -1.06 | -0.55 | -0.17 |
| real | 9 | -2.02 | -0.82 | 11 | +1.32 | -0.00 | -0.18 | -0.37 |
### sem vistas
| estrato | TO>C4.5 n | Δacc | Δfid | TO≤C4.5 n | Δacc | Δfid | todas Δacc | Δfid |
|---|---|---|---|---|---|---|---|---|
| r1:1 | 9 | -1.07 | -1.78 | 7 | +6.05 | +6.62 | +2.04 | +1.90 |
| r4:1 | 9 | -0.48 | -0.30 | 7 | -0.10 | -0.90 | -0.31 | -0.56 |
| r9:1 | 10 | -1.27 | -0.20 | 6 | -0.83 | -1.06 | -1.10 | -0.52 |
| real | 6 | -0.45 | +0.97 | 8 | +0.89 | -0.41 | +0.32 | +0.18 |

r1:1 DS05_acc média exata (todas): 5.551115123125783e-16

## Real por dataset (média sobre 5 seeds, acc/fid em %) e decisões da porta
| dataset | c45 | trepan_original | o_soft05 | o_soft | o_soft_ll | as_trepan | porta (seed:decisão) |
|---|---|---|---|---|---|---|---|
| iris | 95.8/96.8 | 93.7/95.8 | 94.7/95.8 | 93.7/94.7 | 93.2/95.3 | 93.2/95.3 | 7:ineligible, 11:ineligible, 42:ineligible, 123:ineligible, 2024:ineligible |
| wine | 92.9/90.2 | 92.9/93.8 | 95.6/94.7 | 94.2/93.3 | 93.3/92.4 | 92.9/92.0 | 7:gate, 11:gate, 42:gate, 123:gate, 2024:reloaded |
| breast_cancer | 93.0/93.1 | 94.1/94.0 | 93.6/93.1 | 93.6/93.4 | 93.6/94.3 | 94.3/94.4 | 7:gate, 11:reloaded, 42:reloaded, 123:reloaded, 2024:reloaded |
| digits | 85.3/85.3 | 83.8/83.9 | 84.0/84.2 | 84.3/84.6 | 83.7/84.0 | 83.7/84.0 | 7:gate, 11:gate, 42:gate, 123:gate, 2024:gate |

## Execuções com a porta aceite: AS − O_soft+LL e AS − TO (pp)
breast_cancer s11: AS−SLL -0.7/-0.7  AS−TO +0.0/+0.0  NOT_SATISFIED
breast_cancer s42: AS−SLL +2.1/+0.7  AS−TO -1.4/-1.4  NOT_SATISFIED
breast_cancer s123: AS−SLL +0.0/-2.8  AS−TO +0.0/+0.0  NOT_SATISFIED
breast_cancer s2024: AS−SLL +2.1/+3.5  AS−TO +0.0/+1.4  NOT_SATISFIED
wine s2024: AS−SLL -2.2/-2.2  AS−TO +2.2/+2.2  HIERARCHY_INFEASIBLE
