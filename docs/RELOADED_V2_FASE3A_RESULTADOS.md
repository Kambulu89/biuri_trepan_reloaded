# Manifest v2 — Fase 3a: resultados (5 sementes DEV, UTI sintético, ontologia correta)

Âmbito exato: **execução real** do fluxo da GUI (carregar ARFF + OWL, treinar MLP, extrair Original/Reloaded/C4.5) + `core.reloaded_v2_protocol.evaluate_unit` (§9) em 5 unidades
(sementes 42, 7, 123, 2024, 11; dev = 210 linhas, **teste = 90 linhas**, disjunção dev/teste verificada por ids, `hash(teste)` fixado antes dos ajustes, `test_used_for_selection=false`).
Professor T = MLP original (Nível 1), logo fidelidade ao professor = fidelidade ao MLP congelado. **Dados sintéticos, um só dataset, sementes DEV já observadas ⇒ exploratório; não é evidência confirmatória nem prova de superioridade.**
Dados brutos: `validation/benchmark/reloaded_v2_phase3a/unit_seed*.json`; entradas em `.../inputs/`; reconstrução da tabela: `validation/benchmark/reloaded_v2_phase3a_aggregate.py`; driver: `reloaded_v2_phase3a_driver.py`.

## Tabela (diferenças em pp no teste de 90 linhas; `*` = limite inferior bootstrap > 0)
| semente | estado | escolhido | linhas R (seletor+final) | linhas O_T,tuned (variantes) | ratio final R/O | Acc O_T / O_T,tuned / R / C4.5 / Orig.hist | Fid(prof.) O_T / O_T,tuned / R / C4.5 | R≥O_T acc,fid (diff) | R≥O_T,tuned acc,fid (diff) | R≥C4.5 acc,fid (diff) |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | SELECTED_SEMANTIC | reloaded_l0.75 | 428,133 (346,204+81,929) | 426,096 (10; excesso 0) | 2.15 | 80.0 / 72.2 / 71.1 / 72.2 / 76.7 | 80.0 / 85.6 / 80.0 / 83.3 | -8.9, +0.0 | -1.1, -5.6 | -1.1, -3.3 |
| 7 | MIRRORED_ORIGINAL (espelhado) | original | 96,023 (86,666+9,357) | 93,801 (9; excesso 0) | 1.00 | 70.0 / 67.8 / 70.0 / 65.6 / 68.9 | 75.6 / 80.0 / 75.6 / 73.3 | +0.0, +0.0 | +2.2, -4.4 | +4.4, +2.2 |
| 123 | MIRRORED_ORIGINAL (espelhado) | original | 89,256 (80,448+8,808) | 80,451 (8; excesso 0) | 1.00 | 70.0 / 74.4 / 70.0 / 73.3 / 70.0 | 76.7 / 74.4 / 76.7 / 75.6 | +0.0, +0.0 | -4.4, +2.2 | -3.3, +1.1 |
| 2024 | SELECTED_SEMANTIC | reloaded_l0.75 | 426,424 (347,102+79,322) | 390,862 (9; excesso 0) | 2.08 | 63.3 / 66.7 / 70.0 / 71.1 / 61.1 | 81.1 / 80.0 / 74.4 / 75.6 | +6.7*, -6.7 | +3.3, -5.6 | -1.1, -1.1 |
| 11 | MIRRORED_ORIGINAL (espelhado) | original | 190,214 (171,635+18,579) | 189,589 (9; excesso 0) | 1.00 | 71.1 / 71.1 / 71.1 / 64.4 / 68.9 | 84.4 / 84.4 / 84.4 / 82.2 | +0.0, +0.0 | +0.0, +0.0 | +6.7*, +2.2 |

accR_minus_OT: média -0.44 pp; min -8.9; max +6.7; n=5
fidR_minus_OT: média -1.33 pp; min -6.7; max +0.0; n=5
accR_minus_tuned: média -0.00 pp; min -4.4; max +3.3; n=5
fidR_minus_tuned: média -2.67 pp; min -5.6; max +2.2; n=5


## Valores absolutos e complexidade (teste de 90 linhas; MLP = acurácia face aos rótulos reais)
| semente | MLP acc | C4.5 acc/fid | Orig. histórico acc/fid | O_T acc/fid | O_T,tuned acc/fid (semente da variante) | R acc/fid (escolhido) | nós internos/profundidade/literais O_T | O_T,tuned | R |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 70.7 | 72.2/83.3 | 76.7/83.3 | 80.0/80.0 | 72.2/85.6 (seed 49) | 71.1/80.0 (reloaded_l0.75) | 20/7/105 | 30/11/184 | 28/8/159 |
| 7 | 72.0 | 65.6/73.3 | 68.9/76.7 | 70.0/75.6 | 67.8/80.0 (seed 48) | 70.0/75.6 (original) | 8/6/34 | 13/6/60 | 8/6/34 |
| 123 | 61.9 | 73.3/75.6 | 70.0/76.7 | 70.0/76.7 | 74.4/74.4 (seed 47) | 70.0/76.7 (original) | 9/6/41 | 14/6/65 | 9/6/41 |
| 2024 | 66.4 | 71.1/75.6 | 61.1/78.9 | 63.3/81.1 | 66.7/80.0 (seed 44) | 70.0/74.4 (reloaded_l0.75) | 28/7/157 | 21/8/122 | 25/10/158 |
| 11 | 68.9 | 64.4/82.2 | 68.9/80.0 | 71.1/84.4 | 71.1/84.4 (seed 42) | 71.1/84.4 (original) | 23/9/134 | 23/9/134 | 23/9/134 |

A reexecução (com a complexidade capturada) reproduziu **exatamente** a 1.ª passagem nas 5 sementes (mesmas linhas, escolha e métricas). Complexidade = nós internos / profundidade / literais por regra.

## Leitura honesta
* Seletor: 2/5 `SELECTED_SEMANTIC` (λ=0,75), 3/5 `MIRRORED_ORIGINAL` (R ≡ O_T exatamente; diferença 0,0 por construção — não é sucesso).
* Nas 2 unidades selecionadas a condição conjunta **R ≥ O_T (acc e fid) não se verificou em nenhuma**: semente 42: acc −8,9 pp; semente 2024: acc +6,7 pp (estrita) mas fid −6,7 pp ⇒ **compromisso (`TRADEOFF`)**, nunca sucesso.
* Contra o `O_T,tuned` (mesmas linhas totais): acc média 0,00 pp, fid média −2,67 pp. **Sem evidência de vantagem do Reloaded sobre o Original ajustado com o mesmo orçamento.**
* Orçamento: `O_T,tuned` ficou sempre ≤ ao orçamento do Reloaded (excesso 0) e 0,3–8 % abaixo dele (o último ajuste não cabia); o Reloaded selecionado gastou ≈ 11× o ajuste final do Original (seletor 346–347 mil + final 79–82 mil vs 38 mil).
* **Origem do consumo do Reloaded (pergunta do utilizador):** o ajuste final do Reloaded consome ≈ 2,1× o do Original (79–82 mil vs 38 mil). A decomposição por método mostra `predict` ≈ 38–39 mil linhas (≈ o consumo total do Original) **mais** `predict_proba` ≈ 41–42 mil linhas: o Reloaded rotula as mesmas expansões duas vezes (rótulo duro e probabilidade). Hipótese a testar na 3b: uma cache exata (chave = bytes da linha + `oracle_id`) que derive o rótulo duro de `predict_proba` só é válida se `predict == argmax(predict_proba)` para o oráculo; **não medido nem implementado** (a taxa de acertos da cache continua por medir).
* Fidelidade ao MLP congelado = fidelidade ao professor (T = MLP). O Original histórico (espaço original) e o C4.5 reportam-se ao lado.
* Hierarquia conjunta (`evaluate_joint`) **não** foi avaliada aqui (só 5 unidades de um dataset sintético; a hierarquia Original > C4.5 falha em várias sementes, o que é resultado, não correção).

## Contratos executados (Fase 3a)
`tests/test_reloaded_v2_phase3a.py` (13 testes): O_T ≡ Original canónico e contabilidade de linhas == o que o oráculo realmente recebeu (exato, Original e Reloaded); Reloaded λ=0 ≡ O_T (regras, previsões, fluxo ao oráculo); `O_T,tuned` primeira variante = O_T, escolhida reprodutível, orçamento em linhas nunca excedido, orçamento mínimo degenera em O_T; procedimento §9 determinístico, rejeita sobreposição dev/teste, teste nunca chega à seleção/ajustes (mutação com fuga detetada), C4.5 só como relato; blocos de sementes 3001–3030 / 4001–4030 / DEV disjuntos.
