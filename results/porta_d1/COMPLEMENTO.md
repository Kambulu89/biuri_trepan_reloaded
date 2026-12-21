# Porta D1 — complemento descritivo (observed_only, DEV)

Gerado por `validation/benchmark/complement_porta_d1.py` a partir dos mesmos brutos que `REPORT.md`. Não altera nenhuma regra nem
nenhuma decisão do §5; acrescenta veredictos literais, uma análise de sensibilidade e tabelas descritivas.

## P1 — M0 sobrestima a fidelidade (LCB do viés M0 > 0 e |viés| de MV ou ML menor; pares «todos»)

| estrato | viés fid M0 [IC] | \|viés\| MV | \|viés\| ML | P1 |
|---|---|---|---|---|
| real | -0.11 [-1.74; +1.44] | 0.33 | 0.54 | não suportada |
| r1:1 | +1.92 [+0.25; +3.96] | 2.16 | 1.57 | suportada |
| r4:1 | +0.63 [-0.70; +1.96] | 0.19 | 0.67 | não suportada |

## P2 — discriminação por medida e sensibilidade da regra da medida

| estrato | medida | Δ aceites − rejeitadas | Spearman | P2 (ambas > 0) |
|---|---|---|---|---|
| real | M0 | +0.02 | -0.11 | não |
| real | MV | -5.74 | -0.09 | não |
| real | ML | -3.94 | -0.12 | não |
| r1:1 | M0 | +10.01 | +0.50 | sim |
| r1:1 | MV | +9.11 | +0.52 | sim |
| r1:1 | ML | +13.83 | +0.55 | sim |
| r4:1 | M0 | +5.94 | +0.40 | sim |
| r4:1 | MV | +8.59 | +0.31 | sim |
| r4:1 | ML | +8.38 | +0.33 | sim |

- Leitura implementada antes da campanha (diferença **e** Spearman > 0, como P2): candidatas = nenhuma.
- Leitura alternativa (só diferença > 0): candidatas = M0.

## P3/P4 — R − TO, R − perm, R − rand em H (LCB > 0 em acc **e** fid)

| estrato | trilha | comparação | acc [IC] | fid [IC] | LCB > 0 em ambas |
|---|---|---|---|---|---|
| real | r_to | r_to-to | +0.73 [-0.54; +2.11] | +1.80 [+0.85; +3.37] | não |
| real | r_to | r_to-r_to_perm | +1.62 [+1.11; +2.03] | +1.15 [+0.65; +1.72] | sim |
| real | r_to | r_to-r_to_rand | +0.21 [-0.44; +0.88] | -0.02 [-0.56; +0.52] | não |
| real | r_to | **conjunto** | | | **não** |
| real | r_o05 | r_o05-o05 | +0.17 [-0.54; +0.89] | +0.69 [-0.36; +1.74] | não |
| real | r_o05 | r_o05-r_o05_perm | +0.74 [+0.19; +1.26] | +0.22 [-0.64; +1.04] | não |
| real | r_o05 | r_o05-r_o05_rand | +0.64 [-0.24; +1.34] | +0.75 [+0.46; +1.13] | não |
| real | r_o05 | **conjunto** | | | **não** |
| r1:1 | r_to | r_to-to | +5.47 [+4.47; +7.00] | +5.02 [+1.73; +8.04] | sim |
| r1:1 | r_to | r_to-r_to_perm | +0.87 [-3.31; +3.24] | +1.64 [-1.24; +3.47] | não |
| r1:1 | r_to | r_to-r_to_rand | +2.31 [+0.44; +4.82] | +3.29 [+1.42; +5.60] | sim |
| r1:1 | r_to | **conjunto** | | | **não** |
| r1:1 | r_o05 | r_o05-o05 | +5.36 [+3.80; +6.76] | +5.62 [+3.73; +7.87] | sim |
| r1:1 | r_o05 | r_o05-r_o05_perm | +2.27 [-0.64; +4.71] | +0.78 [-3.51; +3.67] | não |
| r1:1 | r_o05 | r_o05-r_o05_rand | +2.49 [+0.36; +5.20] | +4.02 [+2.56; +4.93] | sim |
| r1:1 | r_o05 | **conjunto** | | | **não** |
| r4:1 | r_to | r_to-to | +3.09 [+1.87; +4.31] | +2.62 [-0.13; +5.38] | não |
| r4:1 | r_to | r_to-r_to_perm | +2.60 [+0.80; +4.40] | +1.51 [+0.67; +2.36] | sim |
| r4:1 | r_to | r_to-r_to_rand | +3.11 [+2.33; +3.73] | +2.22 [+0.42; +3.38] | sim |
| r4:1 | r_to | **conjunto** | | | **não** |
| r4:1 | r_o05 | r_o05-o05 | +3.36 [+1.87; +5.27] | +2.60 [+0.53; +4.67] | sim |
| r4:1 | r_o05 | r_o05-r_o05_perm | +3.29 [+1.42; +5.47] | +2.02 [+0.71; +3.49] | sim |
| r4:1 | r_o05 | r_o05-r_o05_rand | +2.89 [+0.73; +4.56] | +3.09 [+1.87; +4.31] | sim |
| r4:1 | r_o05 | **conjunto** | | | **sim** |

## P5 descritivo — AS − o_sel em H, por medida e α (sem medida escolhida não há avaliação formal)

| estrato | medida | α | acc [IC] | fid [IC] | AS ≠ TO | o_sel ≠ TO |
|---|---|---|---|---|---|---|
| real | M0 | 0.05 | +0.00 [+0.00; +0.00] | +0.09 [+0.00; +0.28] | 3/20 | 1/20 |
| real | M0 | 0.10 | -0.19 [-0.56; +0.00] | -0.09 [-0.28; +0.00] | 4/20 | 4/20 |
| real | MV | 0.05 | -0.10 [-0.44; +0.14] | -0.19 [-0.44; +0.00] | 2/20 | 0/20 |
| real | MV | 0.10 | -0.10 [-0.44; +0.14] | -0.19 [-0.44; +0.00] | 2/20 | 0/20 |
| real | ML | 0.05 | -0.15 [-0.44; +0.00] | -0.15 [-0.44; +0.00] | 1/20 | 0/20 |
| real | ML | 0.10 | -0.15 [-0.44; +0.00] | -0.15 [-0.44; +0.00] | 1/20 | 0/20 |
| r1:1 | M0 | 0.05 | +1.24 [+0.67; +1.82] | +2.36 [+0.62; +4.93] | 14/20 | 7/20 |
| r1:1 | M0 | 0.10 | +1.49 [-1.11; +3.67] | +2.67 [-0.58; +6.84] | 18/20 | 15/20 |
| r1:1 | MV | 0.05 | -0.22 [-0.93; +0.49] | -0.16 [-1.42; +1.11] | 8/20 | 5/20 |
| r1:1 | MV | 0.10 | +0.58 [-1.33; +1.96] | +1.49 [-1.11; +4.78] | 12/20 | 8/20 |
| r1:1 | ML | 0.05 | +2.18 [+0.84; +3.51] | +2.00 [-0.84; +4.84] | 11/20 | 5/20 |
| r1:1 | ML | 0.10 | +2.56 [+0.89; +4.64] | +2.69 [-0.56; +6.98] | 13/20 | 9/20 |
| r4:1 | M0 | 0.05 | +1.73 [+0.00; +3.47] | +2.11 [+0.00; +4.27] | 8/20 | 0/20 |
| r4:1 | M0 | 0.10 | +2.13 [+0.80; +3.53] | +2.38 [+0.53; +4.53] | 9/20 | 1/20 |
| r4:1 | MV | 0.05 | +1.58 [+0.00; +3.73] | +1.87 [+0.00; +4.33] | 6/20 | 1/20 |
| r4:1 | MV | 0.10 | +2.04 [+0.00; +4.20] | +2.49 [+0.00; +5.40] | 9/20 | 1/20 |
| r4:1 | ML | 0.05 | +2.02 [+0.00; +4.07] | +2.31 [+0.00; +5.07] | 9/20 | 0/20 |
| r4:1 | ML | 0.10 | +1.89 [-0.27; +4.07] | +2.31 [+0.00; +5.07] | 9/20 | 1/20 |
