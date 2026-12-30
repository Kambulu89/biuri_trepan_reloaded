# Confirmação 4.4: leitura dos resultados

240 de 240 unidades (12 datasets × 10 sementes, famílias P e S), 0 falhas, teste externo. Relatórios abertos por ordem do utilizador em 2026-12-30, com as duas famílias completas.
Números em `RELATORIO_P.md` e `RELATORIO_S.md` (código congelado), confirmados por `recalculo_independente.py` a partir das previsões (`RECALCULO.txt`).

## Decisões pelas regras do pré-registo
| Hipótese | Resultado | Consequência (§7) |
|---|---|---|
| P1: base v4 > TREPAN Original | **suportada**: accuracy +1,76 pp (p = 0,0017), fidelidade +2,29 pp (p = 0,0002) | a base v4 supera o Original |
| P2: base v4 > C4.5 | **não suportada**: accuracy +0,66 pp (p = 0,088); fidelidade +2,38 pp (p = 0,0002) | superioridade sobre o C4.5 não demonstrada |
| S1: v4 + OWL não inferior à base v4 | suportada: limites −0,11 / −0,05 pp | a ontologia não prejudica |
| S2: v4 + OWL > ontologia permutada | **não suportada**: +0,03 pp (p = 0,56) e +0,05 pp (p = 0,62) | ganho da ontologia não demonstrado; a 3b continua desligada |
| S3: v4 + OWL > base v4 | não testada, porque S2 falhou | – |

O ganho de P1 **não é ontológico**: a base v4 não usa ontologia. O requisito da hierarquia conjunta com OWL (CLAUDE.md §2) **não fica confirmado**.

## Leitura descritiva, não pré-registada
- **C4.5:** a base v4 ganha em accuracy em 9 de 12 datasets e perde em `steel_plates_faults` (−1,94 pp), `phishing_websites` (−1,40) e `spambase` (−0,44). Não demonstrado não é o mesmo que igual: o IC vai de −0,17 a +1,49 pp.
  O C4.5 aprende com os rótulos reais e as árvores dele têm em média 160 nós, contra 47 da v4.
- **Ontologia:** o efeito é praticamente nulo. Em 70 das 120 unidades as previsões com e sem ontologia são iguais. Dos cortes oblíquos finais, 14,5 % têm origem nos grupos da ontologia certa e 13,7 % nos das permutadas.
- **Hierarquia conjunta com v4 + OWL (120 unidades):** 79 HIERARCHY_INFEASIBLE, 19 cumprem, 14 NOT_SATISFIED, 8 TRADEOFF. As 79 são unidades em que o próprio Original não supera o C4.5.

## Limites
- 12 datasets é uma amostra pequena; conclusões para subamostras até 5000 linhas.
- As ontologias foram escritas pelo assistente que desenvolveu o método, só com a documentação da UCI (ver `CONGELAMENTO_V4_44.md`).
- `statlog_vehicle_silhouettes` e `image_segmentation` têm linhas aparentadas entre treino e teste: valores absolutos otimistas.
