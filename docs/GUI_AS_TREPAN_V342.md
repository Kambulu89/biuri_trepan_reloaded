# Modo GUI «AS-TREPAN v3.4.2 (experimental)» e seletor do oráculo

## O que é
Terceiro modo de execução da GUI (os outros dois não mudam; a omissão continua a ser INTERACTIVE / EXPLORATORY).
Corre `core/as_trepan.py`: o MESMO código da campanha DEV v3.4.2. O executor `validation/benchmark/run_v34.py` passou a importar daí, e a
equivalência foi provada com 4 unidades reais (iris 42, wine 7, wine 123 e breast_cancer 7; esta última com a porta D1 a aceitar o
AS-TREPAN), com 0 diferenças nos brutos face à campanha.

Apresenta lado a lado: **MLP, TREPAN Original, C4.5, O_soft+LL e AS-TREPAN**, nos painéis Precision, Balanced Accuracy / Macro-F1 e
Fidelidade, e um resumo no separador de resultados (decisão P3/porta D1, z, LCB, folhas lineares, Δ ontológico vs O_soft+LL).

## Como usar
1. Carregar o dataset (ARFF/CSV) e a ontologia OWL (obrigatória neste modo).
2. Em «Modo de execução», escolher **AS-TREPAN v3.4.2 (experimental)**.
3. Em «Oráculo (MLP)», escolher uma das opções:
   - `factory`: o MLP da campanha (omissão).
   - `factory_balanced`: sobreamostragem do treino até à classe maioritária quando o desequilíbrio do treino é ≥ 3; abaixo disso é igual
     ao `factory`.
   - `MLP otimizado`: grelha de arquiteturas escolhida por CV interna com balanced accuracy, só no treino.
4. «Treinar». No fim abre o separador de métricas; «Comparar métricas» volta a mostrar as mesmas métricas, sem recalcular.

O mesmo MLP é congelado e consultado por **todos** os modelos (nunca só pelo Reloaded).

No modo SCIENTIFIC / BENCHMARK, o seletor oferece `factory` (omissão, igual ao anterior) e `factory_balanced`, passado como `oracle_builder`
ao serviço científico. No modo interativo o seletor fica inativo, porque o MLP é o do Optuna.

## Limites (declarados)
- Dados mistos, categóricos ou com ausentes passam pela codificação EC11 por dicionário (`core/ec11_encoding.py`). O dicionário vem dos
  tipos declarados no ARFF (`{a,b,c}`) ou, num CSV, dos níveis observados (uso exploratório, assinalado `inferred_from_data` no resumo).
  As faltas recebem um valor constante mais um indicador; não há estatísticas aprendidas. Dados numéricos limpos seguem o caminho direto,
  inalterado.
- Uma partição holdout 75/25 com seed 42 → `observed_only`. Não é evidência estatística: a campanha de 20 unidades é que é.
- Só a diferença **AS-TREPAN − O_soft+LL** é atribuível à ontologia (as camadas O_soft e folhas lineares existem dos dois lados).
- Não há visualização das árvores neste modo: o runner devolve métricas, não objetos de árvore. Os modelos de outros modos são descartados
  ao terminar, para não se confundirem com este resultado.
- O tempo é o de uma unidade da campanha: segundos na iris, minutos no breast_cancer, e cerca de 1–2 h em datasets como o digits (tuning
  CV 5×3 e porta K = 5). O pipeline não é interrompível a meio; «Cancelar» só impede a publicação do resultado.
