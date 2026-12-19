# Resultados — Oracles O1 (`factory_balanced_calibrated`) e O2 (`optimized_acc`)

Pré-registo: `PREREGISTO_ORACULO_CALIBRADO.md` (commit `afb79cc`). Implementação: commit `9ec9af2`, feito **antes** de correr a avaliação.
- **Brutos:** `results/oracles_o1o2/primary.jsonl` (sha256 `8bf49a76…`) e `secondary.jsonl` (sha256 `f97c37bd…`).
- **Tabela completa:** `results/oracles_o1o2/REPORT.md`, gerada só a partir dos brutos (`python -m validation.benchmark.eval_oracles_o1o2 report`).
- **Estado:** `observed_only`. Os dados são sintéticos genéricos, por isso não há evidência confirmatória nem `statistically_sustained`.

## Avaliação primária (Oracle; 60 unidades = 12 configurações × 5 seeds; nenhuma excluída)

| Critério pré-registado | Valor observado | Exigido | Resultado |
|---|---|---|---|
| O1, razão ≥ 4:1: Δaccuracy vs `factory_balanced` | +2,12 pp | > 0 | **passa** |
| O1, razão ≥ 4:1: ΔBA vs `factory` | +4,99 pp | ≥ 0 | **passa** |
| O2, n = 1200: Δaccuracy vs `optimized` | +4,18 pp | > 0 | **passa** |
| O2, n = 400: Δaccuracy vs `optimized` | +0,23 pp | ≥ 0 | **passa** |
| Controlo: O1 ≡ `factory` com razão 1:1 | 20/20 unidades | todas | **passa** |

**O1, Δaccuracy face ao `factory_balanced` por configuração:**

| | r 4:1, K 2 | r 4:1, K 3 | r 9:1, K 2 | r 9:1, K 3 |
|---|---|---|---|---|
| n 400 | +0,00 | +6,40 | +6,20 | +1,80 |
| n 1200 | +0,80 | −0,07 | +0,93 | +0,87 |

- Os ganhos grandes com n 400 vêm do perfil pelo número original de linhas: sem ele, o `factory_balanced` trocava `lbfgs` por `adam`.
- O1 não é estritamente melhor do que o `factory_balanced` em todas as configurações, porque n 1200 com 4:1 e K 3 dá −0,07.

**O1, balanced accuracy:**
- Fica entre o `factory` e o `factory_balanced`. Com n 1200 e 9:1, K 2: `factory` 64,8, O1 75,4, `factory_balanced` 81,7.
- Em n 400 com 9:1 e K 3, a BA do O1 fica 3,85 pp abaixo da do `factory`.
- É o compromisso esperado da correção de prior: recupera accuracy e cede parte do ganho de BA da sobre-amostragem.

**O2:**
- Ganha em todas as configurações com n 1200, entre +2,7 e +4,9 pp.
- Com n 400 fica entre −0,2 e +1,2 pp.
- Também sobe a BA na maioria das configurações.
- Custo: 20 a 40 configurações × 3 folds por treino; cerca de 30 s por unidade com n 400.

## Equivalência DEV (seed 42)
- O1 = `factory` nos 4 DEV: iris (r = 1,03), wine (1,47), breast_cancer (1,68) e digits (1,05).
- A impressão digital dos pesos (`weights_fingerprint`) e as probabilidades são idênticas.
- **Execução completa do AS-TREPAN** (`run_as_trepan` com o OWL, `factory` vs O1), em iris, wine e breast_cancer:
  - 0 colunas diferentes no quadro de resultados, excluindo os tempos;
  - modelos idênticos: nas três, o mesmo número de nós em todos os braços; em iris e wine, também as mesmas previsões.
- No digits não houve execução completa: a equivalência segue da identidade do Oracle acima, porque com o mesmo Oracle congelado todo o resto
  é determinístico.

## Avaliação secundária (AS-TREPAN completo, seed 101, 12 configurações × 5 Oracles; observed_only, não é critério)

| Oracle | ordem de accuracy AS > TO > C4.5 | fidelidade AS > TO e AS > C4.5 | as duas | TO ≤ C4.5 (cadeia inviável) |
|---|---|---|---|---|
| factory | 3/12 | 5/12 | 3/12 | 6/12 |
| factory_balanced | 1/12 | 6/12 | 1/12 | 8/12 |
| optimized | 1/12 | 5/12 | 1/12 | 6/12 |
| **O1** factory_balanced_calibrated | 2/12 | 6/12 | 2/12 | 5/12 |
| **O2** optimized_acc | 4/12 | 2/12 | 1/12 | 3/12 |

**Leitura:**
- Um MLP melhor **não** produz, por si, a hierarquia conjunta.
- O MLP fica acima do AS-TREPAN em accuracy em 57 das 60 execuções. O estrangulamento está na extração das árvores (AS-TREPAN e TO face ao C4.5), não no Oracle.
- O2 reduz os casos em que o TO fica abaixo do C4.5 (3/12 contra 6/12 do `factory`), mas a fidelidade do AS-TREPAN ganha menos vezes.
- Um Oracle mais complexo é mais difícil de imitar com uma árvore do mesmo orçamento.
- Mudar o Oracle muda o MLP de referência de todos os braços: não é um ganho ontológico (Nível 1).

## Decisão (cabe ao utilizador)
Pelos critérios pré-registados, O1 e O2 passam. Ficam disponíveis como opções do Oracle no modo AS-TREPAN. A opção por omissão continua a ser o `factory`.
