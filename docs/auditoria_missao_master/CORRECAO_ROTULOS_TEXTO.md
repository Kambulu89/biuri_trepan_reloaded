# Correção: rótulos de texto no MLP de produção (impacto para o manifest v2)

## Defeito
Na produção (`core/production_training.py`) e no `core/pipeline_v92.py`, um alvo de texto sem ordem de classes declarada (CSV) chegava ao
MLP sem codificação. O perfil adaptativo (`core/mlp_factory.py`) usa `adam` + `early_stopping` acima do limiar de amostra pequena; com o
scikit-learn fixado no projeto (1.6.1) isso falha (`TypeError: ufunc 'isnan' not supported`, em `MLPClassifier._score_with_function`).
Os ARFF com ordem declarada (`{...}`) já eram convertidos para códigos 0..k−1 e não eram afetados.

## Correção (`core/mlp_labels.py`)
- Rótulos numéricos (inclui os códigos do caminho ARFF): o construtor é chamado exatamente como antes.
- Rótulos de texto: treino com códigos 0..k−1 na ordem lexicográfica (a que o scikit-learn já usava internamente) e modelo exposto por
  `_LabelDecoded` (o mesmo invólucro do construtor `robust`), com `classes_` = rótulos originais; `predict` continua a devolver o texto.
- Aplicada aos construtores `factory` e registados (`ORACLE_BUILDERS`) na produção, e ao `pipeline_v92`. O ficheiro congelado
  `core/scientific_experiment_contract.py` não muda.

## Verificação (execuções reais, 2026-12-13)
| Caso | `main` (`0ad4b5a`) | Correção (`017dbad`) |
|---|---|---|
| `tests/test_mlp_text_labels.py` | — | 4 aprovados (inclui a prova de que o `factory` antigo falha com 900 linhas de texto) |
| Produção, CSV de texto com 360 linhas (antes funcionava) | concluído | concluído; **previsões do MLP, TREPAN Original e Reloaded iguais linha a linha** (`NO`/`Si`), métricas de todos os modelos iguais; `oracle_id` muda (`7c41b2fbb080b93e` → `60e7705012aae885`) porque o modelo passa a estar dentro do invólucro |
| Produção, CSV de texto com 1 400 linhas | **falha** (`TypeError`) | concluído |
| Bateria do A1 (benchmark; iris 42/7, wine 42/7, breast_cancer 42) contra a execução de referência da `main` `bb2a3c6` | — | **igual (tolerância 0) nos 30 pares unidade × braço** e na configuração do tuning (`comparar_por_unidade.py`) |

## Impacto para o v2
- Benchmark (datasets com alvo numérico) e caminho ARFF com ordem declarada: **sem alteração** (provado na bateria do A1; o código só muda
  com rótulos de texto).
- CSV com alvo de texto: previsões e métricas iguais onde antes funcionava; o `oracle_id` desses oráculos muda (representação do modelo),
  por isso artefactos de produção antigos desse tipo não se comparam por `oracle_id` com os novos. Onde antes falhava, passa a treinar.
- Relevante para a campanha confirmatória: os datasets da UCI chegam tipicamente em CSV com alvo de texto e mais de 900 linhas.
