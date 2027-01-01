# C4.5 nativo no BIURI / TREPAN Reloaded

## Identidade do algoritmo

O comparador contém exatamente três árvores:

1. TREPAN Original — árvore substituta do MLP Original;
2. C4.5-Nativo — árvore supervisionada pelos rótulos reais;
3. TREPAN Reloaded — árvore substituta com enriquecimento semântico quando uma
   ontologia válida é carregada.

A MLP continua necessária como caixa-preta/oráculo, mas não participa do ranking
visual das árvores. CART-Entropy foi removido. Weka e Java não são utilizados.

## Implementação

`core/c45_j48_tree.py` preserva o nome físico histórico por compatibilidade com
artefactos antigos, mas o símbolo novo é `C45Tree` e o estimador é
`C45Classifier`.

O algoritmo implementa:

- entropia de Shannon;
- ganho de informação corrigido pela proporção de valores conhecidos;
- escolha do atributo por Gain Ratio, só entre os que têm ganho não inferior à média (tolerância 1e-3);
  os nominais com muitos valores (30% ou mais das linhas de treino) não entram na média, exceto se todos forem assim;
- escolha do limiar, dentro de cada atributo numérico, pelo ganho já com a penalização MDL (o Gain Ratio desempata);
- limiares numéricos em todos os cortes entre valores distintos, desde que cada lado tenha 10% do peso conhecido por
  classe (no mínimo `min_samples_leaf`, no máximo 25);
- split nominal com um ramo por categoria, válido quando pelo menos dois ramos têm `min_samples_leaf`;
  as categorias raras ficam como ramos próprios;
- distribuição fracionária de missing values segundo os pesos dos ramos;
- remoção do atributo nominal após o split e reutilização de atributos contínuos;
- poda pessimista baseada no limite superior do erro e no `confidence_factor`, com *subtree replacement* e *subtree raising*;
- pesos por instância, classificação multiclasse e probabilidades de folha.

### Poda pessimista

Antes da poda, o *collapse* junta de cima para baixo as subárvores que não reduzem o erro de treino
(`collapse_tree=False` desliga-o).

A poda percorre a árvore de baixo para cima. Em cada nó interno compara três erros estimados:

- `errors_tree`: soma dos erros das folhas da subárvore já podada;
- `errors_leaf`: erro se o nó passar a folha;
- `errors_raised`: erro se o nó for substituído pelo filho com mais peso, depois de reencaminhar para ele todas as
  instâncias de treino do nó (incluindo os pesos fracionários dos valores em falta).

O nó passa a folha se `errors_leaf <= errors_tree + 0.1` e `errors_leaf <= errors_raised + 0.1`. Caso contrário, o filho é
elevado se `errors_raised <= errors_tree + 0.1`, e o nó volta a ser avaliado com as novas contagens. Caso contrário, a
subárvore mantém-se. Uma categoria que o filho elevado nunca tinha recebido ganha uma folha própria.

`subtree_raising=False` deixa só a substituição por folha. `pruning_audit_` regista cada operação
(`collapse`, `pessimistic_error_pruning` ou `subtree_raising`), sempre com `uses_test_data=False`. Depois de `fit()` o modelo guarda
apenas contagens de classe.

### Diferenças conhecidas face ao J48

Estão em `KNOWN_DEVIATIONS` (`validation/benchmark/c45_audit.py`):

- o limiar fica no ponto médio; o J48 usa por omissão o maior valor observado que não o excede. A partição do treino é a
  mesma, mas um valor novo entre os dois pode seguir outro ramo;
- as folhas usam suavização de Laplace; o J48 usa frequências. Só muda previsões quando há valores em falta;
- o J48 ignora diferenças entre valores até 1e-5, em valor absoluto. Essa regra faz a árvore depender da unidade de
  medida, por isso não foi adotada.

Em 78 partições, as folhas coincidem com as do J48 predefinido em 77; aplicando a tolerância de 1e-5, em 78. Os testes
comparam quatro datasets do repositório com árvores de referência do J48 (`tests/fixtures/c45_j48_golden.json`).

### `C45Classifier` e `C45Tree`

`C45Classifier()` usa os valores canónicos (`confidence_factor=0.25`, `min_samples_split=4`, `min_samples_leaf=2`,
`max_depth=None`, `subtree_raising=True`, `collapse_tree=True`). `C45Tree.train_c45_tree` escolhe, por omissão, entre quatro configurações por
validação cruzada no treino; `tune_hyperparameters=False` usa os valores canónicos. `n_nodes_native` conta os nós da árvore
n-ária e `n_nodes` os da visão binária usada pela interface.

## Protocolo de comparação

C4.5 é treinado somente no treino externo, recebe apenas atributos ARFF originais
e nunca recebe colunas `onto_*`. A seleção de parâmetros usa exclusivamente folds
internos. O teste bloqueado é usado apenas para a avaliação final, nas mesmas
instâncias usadas por TREPAN Original e TREPAN Reloaded.

Na interface, C4.5 deve aparecer sempre como `C4.5-Nativo`. O identificador
interno legado `c45_j48` é conservado para que resultados e modelos antigos
continuem legíveis; ele não significa integração com J48.
