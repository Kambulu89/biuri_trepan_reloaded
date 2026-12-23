# Campanha DEV 4.1-c — notas ao `REPORT.md`

## Execução
180/180 execuções (E1 80, E3 20, E2 80), 0 falhas, 0 repetições, 2026-12-23 11:37–18:29 UTC. Nenhuma métrica foi lida antes do fim.
Os 180 hashes dos brutos conferem.

## Desvio pós-congelamento (1)
`report_v4_41c.py` parou com `KeyError: 'owl_groups_recovered'` antes de imprimir qualquer resultado: o executor grava `controls[braço][braço]` e o
relatório lia um nível acima. O teste não o apanhou porque os seus dados fabricados tinham a forma errada. Corrigiu-se esse acesso (linha descritiva
«conceitos recuperados») e a forma dos dados do teste. Nenhum contraste, limiar ou regra mudou. O ficheiro `PREREGISTO_V4_41C.sha256` ficou como estava, por isso
acusa esse único ficheiro.

## Recálculo independente (`recalculo_independente.py`, não usa o código do relatório)
- Os 10 contrastes (B1–B5, A1, P1–P3) e os intervalos de E3 (bootstrap exaustivo) coincidem com o relatório a duas casas.
- Um só oráculo por execução em 180/180; nenhum braço v4 treinou com rótulos reais.
- Consultas ao oráculo em E1: O_gmm 22 068, +3a 22 705, +3b 22 802 (+3 %). O controlo das derivadas gasta mais 28 800 linhas de MLP, contadas à parte.

## Limites a ter presentes (análises marcadas * são posteriores e descritivas)
1. **B4 passa, mas em fidelidade é pequeno:** +0,38 pp, com efeito ≥ 2 pp excluído. O critério de 2 pp da §7 aplica-se a B2, não a B4.
2. *O ganho de B4 está quase todo em n = 300: +4,97 / +0,54 pp (acc / fid; em fidelidade o limite inferior é −0,00). Com n = 900: +0,56 / +0,22 pp.
3. **O cenário tem a forma do mecanismo:** as classes dependem de somas ponderadas dentro de conceitos, e a OWL declara esses conceitos.
4. *Em dados reais (E3) não se vê vantagem da ontologia: +3b − permutada = +0,39 [−0,95; 1,73] / +0,59 [−0,95; 2,12];
   +3b − +3a = −0,03 [−0,73; 0,70] / −0,82 [−1,70; 0,02]. Só 4 datasets, já observados.
5. **MLP fraco em E1** (74,1 % de accuracy; o ruído de rótulo põe o teto perto de 95 %). +3b chega a 84,4 % e supera o MLP em 77 de 80 execuções, porque a forma dos cortes filtra erros do
   oráculo. Isto explica o ganho em accuracy ser maior do que em fidelidade.
6. O_gmm ficou abaixo do TREPAN Original em E1 (*−1,23 / −0,89 pp). *Contra o Original, +3b ganha +17,68 / +8,82 pp.
7. **Hierarquia conjunta com +3b:** E1 76/80; E3 5/20, com 11/20 `HIERARCHY_INFEASIBLE` (Original ≤ C4.5). Nenhuma unidade foi excluída.
8. **Consequência para a 4.2:** 3a entra nos dois lados. O ganho ontológico passa a medir-se contra uma base com 3a, isto é, perto de B5 (+3,59 / +0,36 pp em E1) e não de B2 (+18,91 / +9,71 pp).
