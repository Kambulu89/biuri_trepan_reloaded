# Campanha DEV 4.2: leitura dos resultados

460 de 460 execuções, 0 falhas, 27 h 28 min desde o primeiro arranque, no máximo 0,90 GB por processo. Dois reinícios do contentor; só se
repetiram, com as mesmas sementes, unidades que estavam a meio. Números em `RELATORIO_V4_42.md` (relatório congelado) e confirmados por
`recalculo_independente.py`, que não usa o código do relatório.

## Decisões pelas regras da §6
| Mecanismo | Resultado | Consequência |
|---|---|---|
| Folhas v2 | L1, L2 e L3 suportadas; F3 não inferior | entram na base v4, nos dois lados |
| `O_soft(0,5)` | S1 não suportada (+0,01 / +0,01 pp) | fica desligado |
| Ontologia (3b) | R1 e R2 suportadas; **R3 não** (fidelidade +0,08, limite −0,016); **F3 falha** a não-inferioridade na fidelidade (limite −1,07 pp) | ganho sobre a base e sobre a permutada no sintético; não demonstrado além dos conceitos do MLP; **não entra na base** |
| 5a | C1 suportada; F3 não inferior | opção desligada por omissão, nunca atribuída à ontologia |

O texto de consequências do relatório cita só R3 para a ontologia, porque a avalia primeiro. A última linha da tabela da §6 aplica-se também: F3 não
exclui −1 pp na fidelidade, por isso a 3b não entraria mesmo que R3 tivesse passado.

A base v4 que sai destas regras é `O_gmm` + 3a + folhas v2, sem `O_soft`: é o braço `g3a_l`, já medido.

## Limites da interpretação (análises descritivas, não pré-registadas)
- **A hierarquia conjunta em F1 não se deve à ontologia.** `R` cumpre-a em 221 de 240 execuções e `base`, sem ontologia, também em 221. O que a traz são os cortes
  oblíquos livres (3a): +15,14 pp de accuracy e +9,03 pp de fidelidade sobre `g`. As outras 19 são HIERARCHY_INFEASIBLE (Original ≤ C4.5).
- **O ganho da ontologia depende da configuração:** quase todo fora de n = 900 com K = 3, onde é nulo (+0,05 e −0,11 pp de accuracy).
- **O ganho das folhas v2 sobre a v1** (L3) vem de K = 6 e do desequilíbrio; com r1:1 e K = 2 ou 3 é nulo.
- **Dados reais (F3):** 15 de 20 execuções são HIERARCHY_INFEASIBLE, 3 cumprem, 1 é TRADEOFF e 1 NOT_SATISFIED. A falha de não-inferioridade de `R` vem de iris
  (−1,43 pp de fidelidade em 5 execuções). São 4 datasets já observados: potência baixa e nunca confirmatório.
- F1 foi construído para que os conceitos da ontologia fossem a estrutura real. Não demonstra ganho em dados reais.
- São quatro famílias a 5 %, sem correção entre famílias.

## Diferença resolvida no recálculo
Na hierarquia de F3 o recálculo conta 2 TRADEOFF e o relatório 1 TRADEOFF e 1 NOT_SATISFIED. É wine 123, em que a fidelidade de `R` empata com a do Original: o contrato
(`core/hierarchy_contract.py`) só chama TRADEOFF a uma descida. O relatório está certo.

## F3 em números absolutos: a base escolhida (`g3a_l`) e os baselines
Accuracy (média ± desvio-padrão de 5 sementes) / fidelidade ao MLP, em %, medidas em H (dentro do treino; o teste externo não foi avaliado). Descritivo.

| Dataset | MLP | C4.5 | TREPAN Original | `g3a_l` |
|---|---|---|---|---|
| iris | 95,00 ± 1,96 / 100 | 95,00 ± 1,96 / 94,29 | 91,43 ± 4,07 / 96,43 | 95,00 ± 3,19 / 98,57 |
| wine | 97,06 ± 2,08 / 100 | 83,53 ± 4,46 / 83,53 | 90,59 ± 3,83 / 90,59 | 91,76 ± 2,46 / 91,18 |
| breast_cancer | 96,82 ± 1,82 / 100 | 96,07 ± 1,39 / 95,51 | 94,95 ± 2,25 / 93,64 | 97,57 ± 1,70 / 97,76 |
| digits | 97,80 ± 0,54 / 100 | 83,26 ± 0,71 / 82,85 | 80,77 ± 2,21 / 80,83 | 85,82 ± 1,38 / 85,64 |
| média | 96,67 / 100 | 89,47 / 89,04 | 89,44 / 90,37 | 92,54 / 93,29 |

Em média, `g3a_l` supera o Original nas duas métricas nos 4 datasets, e o C4.5 também, exceto em iris, onde empata em accuracy. O Original só supera o C4.5 em accuracy
em wine, por isso a cadeia completa das cinco condições não se cumpre nos outros três. `g3a_l` não usa a ontologia: nenhum destes ganhos se lhe atribui.
