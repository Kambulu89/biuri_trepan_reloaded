# Correções implementadas

Ramo local `auditoria/missao-master`. Nenhum push foi feito. Nenhum baseline, dataset, resultado histórico ou limiar científico foi alterado.

| Commit | Problema | Ficheiros | Reprodução antes | Verificação depois |
|---|---|---|---|---|
| `af02d5d` | P09 — coluna numérica com marcadores de ausente inferida como categórica | `core/data_contract.py` (`_coerce_numeric_text`), `tests/test_audit_numeric_with_missing_tokens.py` | 5 dos 7 testes novos falhavam com o código original | 7 aprovados |
| `16e6be8` | P01 — gate declarava contribuição semântica sem decisão alterada | `core/semantic_contribution_gate.py`, `tests/test_audit_semantic_contribution_gate.py` | Execução real: Breast Cancer, semente 7, estado «SUPPORTED» com impacto 0 (reproduzida exatamente em 2026-11-20 com o mesmo código; com a ordem declarada das classes a semente deixa de exemplificar o defeito, ver `PRODUCAO_BC_RECALCULO.md`) | 3 testes novos + `tests/test_production_semantic_v92.py` aprovados |
| `010619f` | P20 — regressão de `af02d5d`: atributo ARFF nominal `{01,1}` descartado; P21 — ordem declarada do alvo ignorada na produção, `?` no alvo | `core/data_loading.py`, `core/data_contract.py`, `core/evaluation_protocol.py`, `core/pipeline_v92.py`, `core/production_training.py`, `core/benchmark/runner.py`, `gui/biuri_app_complete.py`, `tests/test_arff_declared_schema.py`, `tests/test_identity_metamorphic.py` | 11 de 13 testes ARFF falhavam com o código de `a0ec5dc` (`evidencia/arff_identidade/testes_arff_antes_da_correcao_a0ec5dc.log`) | 13 testes ARFF e 6 de identidade aprovados; ver «Regressão» |
| `03471b9` | P03 (parcial) — produção sem declaração de controlos | `core/production_training.py` (`semantic_attribution_guard`), `scripts/biuri_cli.py` (`--semantic-attribution`), `tests/test_production_attribution_guard.py` | Execução real: Breast Cancer, sementes 7 e 123, `SEMANTIC_CONTRIBUTION_SUPPORTED` sem controlos | 6 testes novos; com o gate, `NOT_ATTRIBUTED` nas 3 sementes; sem o gate, resultados idênticos ao recálculo anterior (`FASE12_RESULTADOS.md`) |

## Detalhe

**P09.** Depois de substituir os marcadores de ausente por `NaN`, as colunas de texto cujos valores presentes são todos números passam a numéricas. O alvo nunca é convertido. Colunas com mistura de texto e números continuam categóricas. Princípio: o tipo inferido não pode depender de existirem ausentes.

**P01.** O gate passa a devolver `NO_SEMANTIC_DECISION_CHANGED` (não aceite) quando o impacto semântico é 0 e nenhuma intervenção EFSR foi aceite. O relatório inclui três campos novos: `evidence_level = "observed_single_split"`, `controls_evaluated = False`, `attributable_to_ontology = False`. O estado `SEMANTIC_CONTRIBUTION_SUPPORTED` mantém-se para os restantes casos, mas agora declara que é um efeito observado numa partição e não uma atribuição.

**P20 e P21 (`010619f`).** O carregador passa o esquema declarado no ARFF (`df.attrs['arff_schema']`). O contrato não converte atributos declarados nominais: `01`, `1` e o ausente ficam três categorias distintas e o atributo chega ao modelo. Com uma ordem de classes declarada (`{1,01}`), `pipeline_v92` e `production_training` treinam com códigos 0..k-1 nessa ordem; previsões, probabilidades e matriz de confusão seguem-na e `?` no alvo nunca é classe. A GUI remove as linhas com alvo ausente antes do treino. O benchmark numérico recusa explicitamente atributos nominais e alvo ausente. Um CSV sem esquema mantém a inferência anterior: sem tipo declarado, `01` e `1` continuam indistinguíveis.

Os testes de identidade (`tests/test_identity_metamorphic.py`: só o nome do ficheiro, só o `dataset_id`, a mesma OWL, previsões do oráculo e de cada árvore comparadas instância a instância, no benchmark, em `production_training` e em `pipeline_v92`) também passam com o código de `a0ec5dc` (`evidencia/arff_identidade/testes_identidade_em_a0ec5dc.log`). A identidade já era preservada; faltava cobertura. Conseguem falhar: uma semente diferente e uma única previsão alterada são detetadas.

### Impacto nas experiências anteriores

| Experiência | Código usado | Passou pelo código afetado? | Categorias suscetíveis de fusão? | Ordem declarada ≠ ordem lexicográfica? | Recalcular? |
|---|---|---|---|---|---|
| Benchmark das fases 1 a 9 (`baseline_main`, `fase2_*` … `fase9`) | Registo de datasets em `validation/benchmark` (`Dataset` em memória; German e Adult com one-hot próprio) | Não: não usa `build_data_contract`, `pipeline_v92` nem `production_training`; `Dataset.from_file` não é usado | — | — | Não |
| Breast Cancer com ontologia enriquecida (`bc_enriched`, `scripts/run_benchmark.py`) | `Dataset.from_file` (ARFF) | Sim, o carregador do benchmark | Não: 30 atributos numéricos | `{M,B}`: a ordem declarada já era usada pelo benchmark; sem `?` no alvo, as novas recusas não se aplicam | Não |
| Produção, Breast Cancer, sementes 42, 7, 123 (`producao_bc/`, `scripts/biuri_cli.py train-production`, 2026-11-11 23:40 a 2026-11-12 00:17; o controlo com `af02d5d` reproduz-as exatamente) | `load_tabular` → `build_data_contract` → `production_training` | Sim | Não: 30 atributos numéricos | **Sim:** declarado `{M,B}`, treinaram com `['B','M']` | **Recalculado** (`PRODUCAO_BC_RECALCULO.md`): a ordem declarada muda a partição estratificada (29, 39 e 36 das 143 instâncias de teste em comum), o MLP e as árvores. Semente 7: 23/27 nós e +0,007 de fidelidade passam a 47/57 nós e +0,035. Documentos atualizados: P01, `AUDITORIA_ALGORITMOS.md` (achado 3), `VALIDACAO_FUNCIONAL.md` |
| Scripts exploratórios da fase 1 (`evidencia/exp_*.py`, `c45_oracle_variant.py`) | `sklearn.datasets` em memória | Não | — | — | Não |

Nenhuma experiência anterior tinha atributos nominais com valores que parecem números a passar pelo código afetado: **não houve fusão em nenhum resultado registado.** A única consequência para resultados anteriores é a ordem das classes nas três execuções de produção do Breast Cancer. Recalculado em 2026-11-20, com controlo de reprodução; ver `PRODUCAO_BC_RECALCULO.md`.

## Regressão

- Suite completa antes das correções: 1732 aprovados, 40 ignorados (`evidencia/pytest_full_baseline.log`).
- Suite completa depois das correções: 1742 aprovados, 40 ignorados (`evidencia/pytest_full_after_fixes.log`). Os 10 testes a mais são os novos.
- Suite completa depois de P20/P21 (código de `010619f`, executada em `7a4ccf7`): 1773 aprovados, 40 ignorados, 0 falhados, código de saída 0 (`evidencia/arff_identidade/pytest_completo_7a4ccf7.log`). Inclui os 19 testes dirigidos novos e os testes acrescentados nas fases 2 a 9.
- Suite completa depois de P03 parcial (código de `03471b9`): 1779 aprovados, 40 ignorados, 0 falhados, código de saída 0 (`evidencia/fase12/pytest_completo_03471b9.log`).

## A6 — ambiente numérico fixo nos pontos de entrada (P13)

- `core/numeric_env.py`: `pin_numeric_threads()` põe `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` e `NUMEXPR_NUM_THREADS` a 1 (sem sobrepor um valor já definido pelo utilizador) e, se o numpy já estiver carregado, limita também as bibliotecas em execução com o `threadpoolctl`. Não define `OPENBLAS_CORETYPE`: forçar um núcleo de CPU, como faz o benchmark num ambiente controlado, pode falhar noutras máquinas.
- Chamado em `run_biuri.py` (antes de importar a GUI), em `gui/biuri_app_complete.py:main`, em `scripts/biuri_cli.py`, em todos os `scripts/run_*.py` e em todos os `run_*.py` da raiz. O benchmark (`validation/benchmark/run.py` e afins) já fixava as mesmas variáveis e não foi alterado.
- O `manifest.json` da produção passa a registar `numeric_environment` (variáveis e threads efetivas por biblioteca).
- Testes (`tests/test_numeric_env_reproducibility.py`): contrato estático sobre todos os pontos de entrada; variáveis e threads efetivas iguais a 1, também quando o numpy já foi importado; valor do utilizador respeitado; dois processos novos treinam o MLP (construtor de produção e treinador da GUI) e obtêm o mesmo `oracle_id`.
- Execução real: `scripts/biuri_cli.py train-production` com o iris, seed 7, duas vezes em processos novos sem variáveis definidas: o mesmo `oracle_id` (`b72d15efbbef14bd`), threads efetivas 1 (OpenMP e OpenBLAS). Os relatórios só diferem em tempos de execução (165 campos) e em `base_oracle_identity`, que é o `id()` do objeto em memória e não uma impressão digital.
- Processos-filho: como as variáveis são escritas em `os.environ` antes de qualquer arranque, os filhos herdam-nas. Verificado em execução (teste `test_child_processes_inherit_single_thread_environment`): `multiprocessing` com `fork`, `spawn` e `forkserver`, `ProcessPoolExecutor` com os três métodos, `subprocess` e `joblib`/`loky` (2 workers) veem as três variáveis a `1` e 1 thread efetiva. Sem `pin_numeric_threads()`, os mesmos filhos ficam com 4 threads (o nº de CPUs), ou 2 no `loky`, que impõe o seu próprio limite; o teste falha nesse caso. O limite do `threadpoolctl` em tempo de execução só vale no processo atual; nos filhos valem as variáveis. O `core/`, a `gui/` e `counterfactuals/` não lançam processos por omissão (`n_jobs = 1` em `core/training_config.py`).
- Limite da evidência: neste ambiente (4 CPUs, MLP pequeno) o treino com 4 threads deu o mesmo `oracle_id` que com 1. O teste protege a reprodutibilidade; não demonstra que, aqui, o multithread a quebrasse. A mudança é a política preventiva pedida pelo plano.
- Suite completa com o código de `a709f6c` (Linux, Python 3.12, série): 1916 aprovados, 40 ignorados, 0 falhados, código de saída 0, 21 min 30 s. O teste dos processos-filho foi acrescentado depois e corrido à parte: aprovado.
- Consequência: resultados de produção ou da GUI obtidos antes, com várias threads, podem diferir nos últimos bits dos obtidos agora. Os resultados históricos não foram alterados. As chaves de cache do tuning (`core/tuning_checkpoint.py`) já incluem `OMP_NUM_THREADS` e `OPENBLAS_NUM_THREADS`, por isso caches antigas da GUI ou da CLI deixam de corresponder e são recalculadas.

## O que não corrigi, e porquê

| Problema | Razão |
|---|---|
| P04 (pré-seleção por variância) | Altera o TREPAN Original, que o `CLAUDE.md` do projeto congela. Não precisa de código: basta `max_features_per_node = nº de atributos`. Proponho-o para um manifest v2. |
| P02, P06, P07 | Alteram o Reloaded ou o protocolo de comparação; exigem um manifest novo e pré-registo. |
| P03, P08 | Mudanças de arquitetura; descritas em `PLANO_CORRECCAO.md`. |
| P05 | Regenerar o manifest é uma decisão do responsável do projeto: fixa uma nova referência. |
| P12, P16 | A missão pede para não eliminar código sem confirmar impacto; há testes que o referenciam. |
