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
