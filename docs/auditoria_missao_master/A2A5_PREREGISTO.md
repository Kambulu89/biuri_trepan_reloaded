# A2 (Original WIDE) + A5 (≥ 5 réplicas) — pré-registo

Escrito e versionado **antes** de qualquer execução avaliada. A campanha só arranca com autorização explícita do responsável.
Itens do `PLANO_CORRECCAO.md`: A2 (P04) e A5 (ruído entre réplicas). Manifest efetivo: `BENCHMARK_MANIFEST_v1.json` (A1: equivalência exata
v1 → `bb2a3c6` em 5 unidades DEV). Nada no núcleo é alterado.

## 1. Executor

`validation/benchmark/run_a2a5.py` (subclasse do `BenchmarkRunner`; nenhum ficheiro congelado tocado):
- **Réplica 0** = braços A–F do benchmark v1, sem alterações. Verificado: previsões e `oracle_id` iguais aos da execução normal do benchmark
  (teste sintético e unidade real iris/42 contra a execução do A1).
- **A5:** réplicas r = 1..4 dos braços TREPAN C, D, E, F com `random_state = semente + 1000·r` (`ArmSpec.seed_offset`). O MLP/FrozenOracle,
  a partição, a configuração estrutural do tuning e o orçamento são os mesmos em todas as réplicas: só a aleatoriedade do extrator varia.
- **A2:** braço `wide_trepan_original` (r = 0..4): TREPAN Original canónico com `max_features_per_node = max(valor do Original, nº de atributos)`.
  O `max` é necessário: o parâmetro também dimensiona o conjunto de literais do m-of-n (`max(8, 3·valor)`), e reduzi-lo quando o limite não corta
  nenhum atributo mudaria a árvore (observado num teste sintético com p = 6). Com p ≤ 12 o WIDE é **exatamente** o Original (testado); com
  p > 12 considera todos os atributos em cada nó.
- Testes: `tests/test_a2a5_executor.py` (5).

## 2. Unidades e custo

- 4 datasets DEV com braços A–F (iris, wine, breast_cancer, digits) × 5 sementes mestras do v1 (42, 7, 123, 2024, 11) = **20 unidades**; 27 braços
  por unidade (6 + 4×4 réplicas + 5 WIDE). Todas reportadas; nenhuma excluída ou repetida.
- Medido: iris/42 = 53 s. Estimativa grosseira (não medida para os outros): breast_cancer ~10 min/unidade; wine na ordem do breast_cancer;
  digits pode chegar a horas por unidade. Total estimado 10–20 CPU-horas (4 núcleos: 3–6 h de relógio), a confirmar com a primeira unidade de cada dataset.

## 3. Medidas e leitura (fixadas antes de correr)

- **Medida por unidade:** média das 5 réplicas por braço (accuracy nos rótulos reais, fidelidade ao MLP, balanced accuracy, macro-F1, nós).
- **A5 — ruído:** desvio-padrão entre réplicas por braço e unidade. Diferenças entre braços menores do que esse desvio **não são interpretadas**.
- **A2 — efeito da pré-seleção (P04):** WIDE − Original por unidade (média das réplicas). Esperado: 0 exato no iris (p = 4); interpretável em wine (13),
  breast_cancer (30) e digits (64).
- **Comparação da ontologia contra o WIDE** (o que o plano pede): E (Reloaded + OWL) − WIDE e E − Original, em accuracy e fidelidade, lado a lado.
  Se E > Original mas E ≤ WIDE, o ganho é atribuível à remoção do limite de atributos e não à ontologia.
- **Inferência:** unidade de inferência = dataset (4); bootstrap emparelhado sobre as 5 sementes dentro de cada dataset (descritivo, não confirmatório:
  datasets DEV já observados). Estados: `observed_only` / `statistically_sustained` como no `CLAUDE.md`; nenhuma superioridade se declara daqui.
- **Proibido:** alterar braços, réplicas, sementes ou leitura depois de ver resultados.
