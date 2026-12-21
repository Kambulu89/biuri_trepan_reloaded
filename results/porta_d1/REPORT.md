# Diagnóstico da porta D1 — relatório reconstruído só dos brutos (observed_only, DEV)

Execuções: 60 de 60. Integridade dos brutos (UNIT_SHA256): OK.

Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); sinais −/+/0 por unidade. Valores em pp. Escolhas de medida e de α: só com H (§5).

## Elegibilidade (z ≥ 2)

| estrato | execuções | elegíveis (treino completo) | elegíveis (T₁) |
|---|---|---|---|
| real | 20 | 15 | 15 |
| r1:1 | 20 | 20 | 20 |
| r4:1 | 20 | 20 | 20 |

Verificação de manipulação (sintético, ≥ 80 % elegíveis): 100 % → VÁLIDO

## P1 — viés da estimativa da porta (Δ̂ em T₁ − Δ realizado em H)

| estrato | pares | medida | métrica | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|---|---|
| real | R | M0 | fid | +0.58 | [-1.93; +3.52] | 1/2/0 | 3 |
| real | R | M0 | acc | +0.44 | [-1.33; +2.79] | 2/1/0 | 3 |
| real | R | MV | fid | -0.34 | [-2.51; +1.98] | 2/1/0 | 3 |
| real | R | MV | acc | +0.44 | [-1.33; +2.79] | 2/1/0 | 3 |
| real | R | ML | fid | -0.61 | [-2.78; +1.53] | 2/1/0 | 3 |
| real | R | ML | acc | +0.44 | [-1.33; +2.79] | 2/1/0 | 3 |
| real | AS | M0 | fid | -0.39 | [-1.91; +0.83] | 2/2/0 | 4 |
| real | AS | M0 | acc | +0.51 | [-0.31; +1.33] | 1/3/0 | 4 |
| real | AS | MV | fid | -0.32 | [-0.98; +0.21] | 2/2/0 | 4 |
| real | AS | MV | acc | +0.51 | [-0.31; +1.33] | 1/3/0 | 4 |
| real | AS | ML | fid | -0.64 | [-1.96; +0.23] | 3/1/0 | 4 |
| real | AS | ML | acc | +0.51 | [-0.31; +1.33] | 1/3/0 | 4 |
| real | todos | M0 | fid | -0.11 | [-1.74; +1.44] | 2/2/0 | 4 |
| real | todos | M0 | acc | +0.54 | [-0.45; +1.53] | 1/3/0 | 4 |
| real | todos | MV | fid | -0.33 | [-1.32; +0.58] | 3/1/0 | 4 |
| real | todos | MV | acc | +0.54 | [-0.45; +1.53] | 1/3/0 | 4 |
| real | todos | ML | fid | -0.54 | [-1.88; +0.41] | 2/2/0 | 4 |
| real | todos | ML | acc | +0.54 | [-0.45; +1.53] | 1/3/0 | 4 |
| r1:1 | R | M0 | fid | +2.47 | [+0.83; +4.74] | 0/4/0 | 4 |
| r1:1 | R | M0 | acc | +2.05 | [-0.20; +5.94] | 1/3/0 | 4 |
| r1:1 | R | MV | fid | +2.20 | [-0.30; +4.71] | 1/3/0 | 4 |
| r1:1 | R | MV | acc | +2.05 | [-0.20; +5.94] | 1/3/0 | 4 |
| r1:1 | R | ML | fid | +1.70 | [-0.46; +3.85] | 1/3/0 | 4 |
| r1:1 | R | ML | acc | +2.05 | [-0.20; +5.94] | 1/3/0 | 4 |
| r1:1 | AS | M0 | fid | +1.64 | [-0.08; +3.57] | 1/3/0 | 4 |
| r1:1 | AS | M0 | acc | +1.40 | [+0.20; +3.10] | 1/3/0 | 4 |
| r1:1 | AS | MV | fid | +2.13 | [+0.40; +3.87] | 1/3/0 | 4 |
| r1:1 | AS | MV | acc | +1.40 | [+0.20; +3.10] | 1/3/0 | 4 |
| r1:1 | AS | ML | fid | +1.51 | [-0.36; +3.19] | 1/3/0 | 4 |
| r1:1 | AS | ML | acc | +1.40 | [+0.20; +3.10] | 1/3/0 | 4 |
| r1:1 | todos | M0 | fid | +1.92 | [+0.25; +3.96] | 1/3/0 | 4 |
| r1:1 | todos | M0 | acc | +1.62 | [+0.22; +3.99] | 0/4/0 | 4 |
| r1:1 | todos | MV | fid | +2.16 | [+0.17; +4.15] | 1/3/0 | 4 |
| r1:1 | todos | MV | acc | +1.62 | [+0.22; +3.99] | 0/4/0 | 4 |
| r1:1 | todos | ML | fid | +1.57 | [-0.36; +3.41] | 1/3/0 | 4 |
| r1:1 | todos | ML | acc | +1.62 | [+0.22; +3.99] | 0/4/0 | 4 |
| r4:1 | R | M0 | fid | +1.29 | [-0.44; +3.09] | 1/3/0 | 4 |
| r4:1 | R | M0 | acc | -0.20 | [-0.49; +0.11] | 3/1/0 | 4 |
| r4:1 | R | MV | fid | +0.46 | [-0.71; +1.74] | 2/2/0 | 4 |
| r4:1 | R | MV | acc | -0.20 | [-0.49; +0.11] | 3/1/0 | 4 |
| r4:1 | R | ML | fid | +0.84 | [-0.80; +2.64] | 2/2/0 | 4 |
| r4:1 | R | ML | acc | -0.20 | [-0.49; +0.11] | 3/1/0 | 4 |
| r4:1 | AS | M0 | fid | +0.30 | [-1.15; +1.63] | 1/3/0 | 4 |
| r4:1 | AS | M0 | acc | +0.30 | [-0.37; +1.41] | 3/1/0 | 4 |
| r4:1 | AS | MV | fid | +0.06 | [-1.27; +1.38] | 2/2/0 | 4 |
| r4:1 | AS | MV | acc | +0.30 | [-0.37; +1.41] | 3/1/0 | 4 |
| r4:1 | AS | ML | fid | +0.59 | [-0.67; +1.84] | 2/2/0 | 4 |
| r4:1 | AS | ML | acc | +0.30 | [-0.37; +1.41] | 3/1/0 | 4 |
| r4:1 | todos | M0 | fid | +0.63 | [-0.70; +1.96] | 1/3/0 | 4 |
| r4:1 | todos | M0 | acc | +0.13 | [-0.38; +0.84] | 2/2/0 | 4 |
| r4:1 | todos | MV | fid | +0.19 | [-1.08; +1.46] | 2/2/0 | 4 |
| r4:1 | todos | MV | acc | +0.13 | [-0.38; +0.84] | 2/2/0 | 4 |
| r4:1 | todos | ML | fid | +0.67 | [-0.71; +2.06] | 2/2/0 | 4 |
| r4:1 | todos | ML | acc | +0.13 | [-0.38; +0.84] | 2/2/0 | 4 |

## P2 — discriminação (trilha R: Δ_H acc+fid das aceites − rejeitadas) e Spearman(Δ̂, Δ_H)

| estrato | medida | aceites | rejeitadas | discriminação | Spearman (todos os pares) |
|---|---|---|---|---|---|
| real | M0 | 9 | 21 | +0.02 | -0.11 |
| real | MV | 5 | 25 | -5.74 | -0.09 |
| real | ML | 5 | 25 | -3.94 | -0.12 |
| r1:1 | M0 | 33 | 7 | +10.01 | +0.50 |
| r1:1 | MV | 25 | 15 | +9.11 | +0.52 |
| r1:1 | ML | 26 | 14 | +13.83 | +0.55 |
| r4:1 | M0 | 21 | 19 | +5.94 | +0.40 |
| r4:1 | MV | 17 | 23 | +8.59 | +0.31 |
| r4:1 | ML | 18 | 22 | +8.38 | +0.33 |

**Regra da medida (§5):** nenhuma medida discrimina em todos os estratos ⇒ a porta não se altera

## P3/P4 — atribuição ontológica em H (R − referência)

| estrato | comparação | métrica | média | IC 95 % | sinais −/+/0 | unidades |
|---|---|---|---|---|---|---|
| real | r_to-to | acc | +0.73 | [-0.54; +2.11] | 2/2/0 | 4 |
| real | r_to-to | fid | +1.80 | [+0.85; +3.37] | 0/4/0 | 4 |
| real | r_to-r_to_perm | acc | +1.62 | [+1.11; +2.03] | 0/4/0 | 4 |
| real | r_to-r_to_perm | fid | +1.15 | [+0.65; +1.72] | 0/4/0 | 4 |
| real | r_to-r_to_rand | acc | +0.21 | [-0.44; +0.88] | 1/3/0 | 4 |
| real | r_to-r_to_rand | fid | -0.02 | [-0.56; +0.52] | 2/1/1 | 4 |
| real | r_o05-o05 | acc | +0.17 | [-0.54; +0.89] | 2/2/0 | 4 |
| real | r_o05-o05 | fid | +0.69 | [-0.36; +1.74] | 2/2/0 | 4 |
| real | r_o05-r_o05_perm | acc | +0.74 | [+0.19; +1.26] | 1/3/0 | 4 |
| real | r_o05-r_o05_perm | fid | +0.22 | [-0.64; +1.04] | 1/2/1 | 4 |
| real | r_o05-r_o05_rand | acc | +0.64 | [-0.24; +1.34] | 1/3/0 | 4 |
| real | r_o05-r_o05_rand | fid | +0.75 | [+0.46; +1.13] | 0/4/0 | 4 |
| r1:1 | r_to-to | acc | +5.47 | [+4.47; +7.00] | 0/4/0 | 4 |
| r1:1 | r_to-to | fid | +5.02 | [+1.73; +8.04] | 1/3/0 | 4 |
| r1:1 | r_to-r_to_perm | acc | +0.87 | [-3.31; +3.24] | 1/3/0 | 4 |
| r1:1 | r_to-r_to_perm | fid | +1.64 | [-1.24; +3.47] | 1/3/0 | 4 |
| r1:1 | r_to-r_to_rand | acc | +2.31 | [+0.44; +4.82] | 0/3/1 | 4 |
| r1:1 | r_to-r_to_rand | fid | +3.29 | [+1.42; +5.60] | 0/4/0 | 4 |
| r1:1 | r_o05-o05 | acc | +5.36 | [+3.80; +6.76] | 0/4/0 | 4 |
| r1:1 | r_o05-o05 | fid | +5.62 | [+3.73; +7.87] | 0/4/0 | 4 |
| r1:1 | r_o05-r_o05_perm | acc | +2.27 | [-0.64; +4.71] | 1/3/0 | 4 |
| r1:1 | r_o05-r_o05_perm | fid | +0.78 | [-3.51; +3.67] | 1/3/0 | 4 |
| r1:1 | r_o05-r_o05_rand | acc | +2.49 | [+0.36; +5.20] | 1/3/0 | 4 |
| r1:1 | r_o05-r_o05_rand | fid | +4.02 | [+2.56; +4.93] | 0/4/0 | 4 |
| r4:1 | r_to-to | acc | +3.09 | [+1.87; +4.31] | 0/4/0 | 4 |
| r4:1 | r_to-to | fid | +2.62 | [-0.13; +5.38] | 1/2/1 | 4 |
| r4:1 | r_to-r_to_perm | acc | +2.60 | [+0.80; +4.40] | 0/4/0 | 4 |
| r4:1 | r_to-r_to_perm | fid | +1.51 | [+0.67; +2.36] | 0/4/0 | 4 |
| r4:1 | r_to-r_to_rand | acc | +3.11 | [+2.33; +3.73] | 0/4/0 | 4 |
| r4:1 | r_to-r_to_rand | fid | +2.22 | [+0.42; +3.38] | 1/3/0 | 4 |
| r4:1 | r_o05-o05 | acc | +3.36 | [+1.87; +5.27] | 0/4/0 | 4 |
| r4:1 | r_o05-o05 | fid | +2.60 | [+0.53; +4.67] | 1/3/0 | 4 |
| r4:1 | r_o05-r_o05_perm | acc | +3.29 | [+1.42; +5.47] | 0/4/0 | 4 |
| r4:1 | r_o05-r_o05_perm | fid | +2.02 | [+0.71; +3.49] | 0/4/0 | 4 |
| r4:1 | r_o05-r_o05_rand | acc | +2.89 | [+0.73; +4.56] | 1/3/0 | 4 |
| r4:1 | r_o05-r_o05_rand | fid | +3.09 | [+1.87; +4.31] | 0/4/0 | 4 |

## AS e o_sel em H (saída − TO), por medida e α

| estrato | sistema | medida | α | métrica | média | IC 95 % | sinais | unidades |
|---|---|---|---|---|---|---|---|---|
| real | AS | M0 | 0.05 | acc | +0.09 | [+0.00; +0.28] | 0/1/3 | 4 |
| real | AS | M0 | 0.05 | fid | +0.37 | [+0.00; +1.12] | 0/1/3 | 4 |
| real | o_sel | M0 | 0.05 | acc | +0.09 | [+0.00; +0.28] | 0/1/3 | 4 |
| real | o_sel | M0 | 0.05 | fid | +0.28 | [+0.00; +0.84] | 0/1/3 | 4 |
| real | AS | M0 | 0.10 | acc | -0.09 | [-0.28; +0.00] | 1/0/3 | 4 |
| real | AS | M0 | 0.10 | fid | +0.28 | [+0.00; +0.84] | 0/1/3 | 4 |
| real | o_sel | M0 | 0.10 | acc | +0.09 | [+0.00; +0.28] | 0/1/3 | 4 |
| real | o_sel | M0 | 0.10 | fid | +0.37 | [+0.00; +1.12] | 0/1/3 | 4 |
| real | AS | MV | 0.05 | acc | -0.10 | [-0.44; +0.14] | 1/1/2 | 4 |
| real | AS | MV | 0.05 | fid | -0.19 | [-0.44; +0.00] | 2/0/2 | 4 |
| real | o_sel | MV | 0.05 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | o_sel | MV | 0.05 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | AS | MV | 0.10 | acc | -0.10 | [-0.44; +0.14] | 1/1/2 | 4 |
| real | AS | MV | 0.10 | fid | -0.19 | [-0.44; +0.00] | 2/0/2 | 4 |
| real | o_sel | MV | 0.10 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | o_sel | MV | 0.10 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | AS | ML | 0.05 | acc | -0.15 | [-0.44; +0.00] | 1/0/3 | 4 |
| real | AS | ML | 0.05 | fid | -0.15 | [-0.44; +0.00] | 1/0/3 | 4 |
| real | o_sel | ML | 0.05 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | o_sel | ML | 0.05 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | AS | ML | 0.10 | acc | -0.15 | [-0.44; +0.00] | 1/0/3 | 4 |
| real | AS | ML | 0.10 | fid | -0.15 | [-0.44; +0.00] | 1/0/3 | 4 |
| real | o_sel | ML | 0.10 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| real | o_sel | ML | 0.10 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r1:1 | AS | M0 | 0.05 | acc | +3.80 | [+2.27; +6.56] | 0/4/0 | 4 |
| r1:1 | AS | M0 | 0.05 | fid | +4.64 | [+2.22; +7.07] | 0/4/0 | 4 |
| r1:1 | o_sel | M0 | 0.05 | acc | +2.56 | [+0.47; +5.78] | 0/3/1 | 4 |
| r1:1 | o_sel | M0 | 0.05 | fid | +2.29 | [+0.38; +5.07] | 0/3/1 | 4 |
| r1:1 | AS | M0 | 0.10 | acc | +5.38 | [+3.20; +8.44] | 0/4/0 | 4 |
| r1:1 | AS | M0 | 0.10 | fid | +5.93 | [+2.80; +9.07] | 0/4/0 | 4 |
| r1:1 | o_sel | M0 | 0.10 | acc | +3.89 | [+1.42; +6.51] | 0/4/0 | 4 |
| r1:1 | o_sel | M0 | 0.10 | fid | +3.27 | [+0.60; +6.09] | 1/3/0 | 4 |
| r1:1 | AS | MV | 0.05 | acc | +1.76 | [-0.44; +3.98] | 1/3/0 | 4 |
| r1:1 | AS | MV | 0.05 | fid | +1.69 | [-0.00; +3.87] | 1/2/1 | 4 |
| r1:1 | o_sel | MV | 0.05 | acc | +1.98 | [+0.47; +4.04] | 0/3/1 | 4 |
| r1:1 | o_sel | MV | 0.05 | fid | +1.84 | [+0.38; +3.73] | 0/3/1 | 4 |
| r1:1 | AS | MV | 0.10 | acc | +3.20 | [+2.36; +4.40] | 0/4/0 | 4 |
| r1:1 | AS | MV | 0.10 | fid | +3.64 | [+1.36; +5.78] | 1/3/0 | 4 |
| r1:1 | o_sel | MV | 0.10 | acc | +2.62 | [+0.62; +5.78] | 0/4/0 | 4 |
| r1:1 | o_sel | MV | 0.10 | fid | +2.16 | [-0.02; +5.07] | 1/3/0 | 4 |
| r1:1 | AS | ML | 0.05 | acc | +3.62 | [+2.20; +5.73] | 0/4/0 | 4 |
| r1:1 | AS | ML | 0.05 | fid | +3.29 | [+0.58; +6.00] | 1/3/0 | 4 |
| r1:1 | o_sel | ML | 0.05 | acc | +1.44 | [+0.47; +2.44] | 0/3/1 | 4 |
| r1:1 | o_sel | ML | 0.05 | fid | +1.29 | [+0.38; +2.07] | 0/3/1 | 4 |
| r1:1 | AS | ML | 0.10 | acc | +4.53 | [+2.76; +6.31] | 0/4/0 | 4 |
| r1:1 | AS | ML | 0.10 | fid | +4.53 | [+1.33; +7.73] | 1/3/0 | 4 |
| r1:1 | o_sel | ML | 0.10 | acc | +1.98 | [+0.13; +4.40] | 0/3/1 | 4 |
| r1:1 | o_sel | ML | 0.10 | fid | +1.84 | [+0.33; +3.96] | 0/3/1 | 4 |
| r4:1 | AS | M0 | 0.05 | acc | +1.73 | [+0.00; +3.47] | 0/2/2 | 4 |
| r4:1 | AS | M0 | 0.05 | fid | +2.11 | [+0.00; +4.27] | 0/2/2 | 4 |
| r4:1 | o_sel | M0 | 0.05 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | o_sel | M0 | 0.05 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | AS | M0 | 0.10 | acc | +2.00 | [+0.53; +3.53] | 0/3/1 | 4 |
| r4:1 | AS | M0 | 0.10 | fid | +2.38 | [+0.53; +4.53] | 0/3/1 | 4 |
| r4:1 | o_sel | M0 | 0.10 | acc | -0.13 | [-0.40; +0.00] | 1/0/3 | 4 |
| r4:1 | o_sel | M0 | 0.10 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | AS | MV | 0.05 | acc | +1.71 | [+0.27; +3.87] | 0/3/1 | 4 |
| r4:1 | AS | MV | 0.05 | fid | +1.87 | [+0.00; +4.33] | 0/2/2 | 4 |
| r4:1 | o_sel | MV | 0.05 | acc | +0.13 | [+0.00; +0.40] | 0/1/3 | 4 |
| r4:1 | o_sel | MV | 0.05 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | AS | MV | 0.10 | acc | +2.18 | [+0.27; +4.33] | 0/3/1 | 4 |
| r4:1 | AS | MV | 0.10 | fid | +2.49 | [+0.00; +5.40] | 0/2/2 | 4 |
| r4:1 | o_sel | MV | 0.10 | acc | +0.13 | [+0.00; +0.40] | 0/1/3 | 4 |
| r4:1 | o_sel | MV | 0.10 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | AS | ML | 0.05 | acc | +2.02 | [+0.00; +4.07] | 0/2/2 | 4 |
| r4:1 | AS | ML | 0.05 | fid | +2.31 | [+0.00; +5.07] | 0/2/2 | 4 |
| r4:1 | o_sel | ML | 0.05 | acc | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | o_sel | ML | 0.05 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |
| r4:1 | AS | ML | 0.10 | acc | +2.02 | [+0.00; +4.07] | 0/2/2 | 4 |
| r4:1 | AS | ML | 0.10 | fid | +2.31 | [+0.00; +5.07] | 0/2/2 | 4 |
| r4:1 | o_sel | ML | 0.10 | acc | +0.13 | [+0.00; +0.40] | 0/1/3 | 4 |
| r4:1 | o_sel | ML | 0.10 | fid | +0.00 | [+0.00; +0.00] | 0/0/4 | 4 |

## Teste (descritivo; nunca usado em escolhas): estados de `evaluate_global` e nós

| estrato | sistema | medida | α | estados | nós (média) | saídas |
|---|---|---|---|---|---|---|
| real | AS | ML | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 2 | 77.5 | r_o05 1, r_to 2, trepan_original 17 |
| real | AS | ML | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 2 | 77.5 | r_o05 1, r_to 2, trepan_original 17 |
| real | AS | M0 | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 7, TRADEOFF 1 | 77.2 | o05_ll 1, r_to 1, trepan_original 18 |
| real | AS | M0 | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 2 | 77.4 | o05 1, o05_ll 1, r_o05 1, r_to 3, trepan_original 14 |
| real | AS | MV | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 2 | 77.5 | r_o05 1, r_to 2, trepan_original 17 |
| real | AS | MV | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 6, TRADEOFF 2 | 77.0 | o05 1, r_o05 1, r_to 2, trepan_original 16 |
| real | G0 | - | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 7, TRADEOFF 1 | 78.6 | as_trepan 20 |
| real | R(o05) | ML | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 5, TRADEOFF 2 | 79.3 | o05 16, r_o05 4 |
| real | R(o05) | M0 | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 4, TRADEOFF 2 | 79.9 | o05 15, r_o05 5 |
| real | R(o05) | MV | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 5, TRADEOFF 2 | 78.7 | o05 17, r_o05 3 |
| real | R(to) | ML | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 6, TRADEOFF 1 | 78.2 | r_to 5, trepan_original 15 |
| real | R(to) | M0 | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 78.8 | r_to 7, trepan_original 13 |
| real | R(to) | MV | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 6, TRADEOFF 1 | 78.1 | r_to 4, trepan_original 16 |
| real | o_sel | ML | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 7, TRADEOFF 2 | 76.5 | o05_ll 1, trepan_original 19 |
| real | o_sel | ML | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 7, TRADEOFF 2 | 76.5 | o05_ll 1, trepan_original 19 |
| real | o_sel | M0 | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 7, TRADEOFF 2 | 76.0 | o05 1, o05_ll 2, trepan_original 17 |
| real | o_sel | M0 | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 7, TRADEOFF 2 | 76.0 | o05 1, o05_ll 2, trepan_original 17 |
| real | o_sel | MV | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 | 75.8 | o05 1, trepan_original 19 |
| real | o_sel | MV | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 8, TRADEOFF 1 | 75.8 | o05 1, trepan_original 19 |
| r1:1 | AS | ML | 0.05 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 39.5 | o05_ll 1, r_o05 6, r_to 5, trepan_original 8 |
| r1:1 | AS | ML | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 38.5 | o05_ll 2, r_o05 9, r_to 6, trepan_original 3 |
| r1:1 | AS | M0 | 0.05 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 37.7 | o05_ll 2, r_o05 6, r_to 9, trepan_original 3 |
| r1:1 | AS | M0 | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 37.7 | o05_ll 2, r_o05 6, r_to 9, trepan_original 3 |
| r1:1 | AS | MV | 0.05 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 38.0 | o05_ll 3, r_o05 6, r_to 3, trepan_original 8 |
| r1:1 | AS | MV | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 37.7 | o05_ll 4, r_o05 7, r_to 5, trepan_original 4 |
| r1:1 | G0 | - | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 4 | 38.1 | as_trepan 20 |
| r1:1 | R(o05) | ML | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, TRADEOFF 2 | 38.6 | o05 7, r_o05 13 |
| r1:1 | R(o05) | M0 | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, TRADEOFF 2 | 37.5 | o05 3, r_o05 17 |
| r1:1 | R(o05) | MV | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, TRADEOFF 2 | 37.6 | o05 8, r_o05 12 |
| r1:1 | R(to) | ML | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 38.5 | r_to 15, trepan_original 5 |
| r1:1 | R(to) | M0 | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 38.0 | r_to 16, trepan_original 4 |
| r1:1 | R(to) | MV | - | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 2 | 38.4 | r_to 14, trepan_original 6 |
| r1:1 | o_sel | ML | 0.05 | HIERARCHY_INFEASIBLE 16, NOT_SATISFIED 4 | 38.5 | o05_ll 8, trepan_original 12 |
| r1:1 | o_sel | ML | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 3 | 38.6 | o05_ll 11, trepan_original 9 |
| r1:1 | o_sel | M0 | 0.05 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 3 | 38.6 | o05_ll 10, trepan_original 10 |
| r1:1 | o_sel | M0 | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 3 | 39.3 | o05_ll 14, trepan_original 6 |
| r1:1 | o_sel | MV | 0.05 | HIERARCHY_INFEASIBLE 16, NOT_SATISFIED 4 | 38.5 | o05_ll 8, trepan_original 12 |
| r1:1 | o_sel | MV | 0.10 | HIERARCHY_INFEASIBLE 16, JOINT_HIERARCHY_SATISFIED 1, NOT_SATISFIED 3 | 38.6 | o05_ll 9, trepan_original 11 |
| r4:1 | AS | ML | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 41.2 | r_o05 2, r_to 6, trepan_original 12 |
| r4:1 | AS | ML | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 41.8 | r_o05 2, r_to 8, trepan_original 10 |
| r4:1 | AS | M0 | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 40.4 | r_o05 3, r_to 7, trepan_original 10 |
| r4:1 | AS | M0 | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 40.9 | r_o05 3, r_to 8, trepan_original 9 |
| r4:1 | AS | MV | 0.05 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 40.7 | r_o05 4, r_to 4, trepan_original 12 |
| r4:1 | AS | MV | 0.10 | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 3, NOT_SATISFIED 5, TRADEOFF 1 | 41.3 | r_o05 4, r_to 6, trepan_original 10 |
| r4:1 | G0 | - | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 3, TRADEOFF 1 | 40.2 | as_trepan 20 |
| r4:1 | R(o05) | ML | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 5, TRADEOFF 2 | 40.7 | o05 11, r_o05 9 |
| r4:1 | R(o05) | M0 | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 4, TRADEOFF 3 | 39.5 | o05 6, r_o05 14 |
| r4:1 | R(o05) | MV | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 2, NOT_SATISFIED 5, TRADEOFF 2 | 39.2 | o05 11, r_o05 9 |
| r4:1 | R(to) | ML | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 3, TRADEOFF 1 | 40.4 | r_to 12, trepan_original 8 |
| r4:1 | R(to) | M0 | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 3, TRADEOFF 1 | 40.0 | r_to 12, trepan_original 8 |
| r4:1 | R(to) | MV | - | HIERARCHY_INFEASIBLE 11, JOINT_HIERARCHY_SATISFIED 5, NOT_SATISFIED 3, TRADEOFF 1 | 40.6 | r_to 11, trepan_original 9 |
| r4:1 | o_sel | ML | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
| r4:1 | o_sel | ML | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
| r4:1 | o_sel | M0 | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
| r4:1 | o_sel | M0 | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
| r4:1 | o_sel | MV | 0.05 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
| r4:1 | o_sel | MV | 0.10 | HIERARCHY_INFEASIBLE 11, NOT_SATISFIED 9 | 37.9 | trepan_original 20 |
