# Emenda v3.4.2 ao pré-registo da ablação v3.4

Estado: **decidida pelo utilizador em 2026-12-16, depois do piloto DEV v3.4.1 da seed 42** (digits e breast_cancer, código `db33079`, brutos no
ramo `results/v3.4.1-ablacao-dev`) **e de dois diagnósticos só de leitura** sobre essa seed. Documentos de base: `PREREGISTO_ABLACAO_V34.md`
e `EMENDA_V34_1.md`, que não são alterados. Esta emenda acrescenta-lhes os dois pontos abaixo; E1 e E2 mantêm-se.

## Transparência

- Tal como a v3.4.1, esta emenda foi motivada por resultados já observados na seed 42 (`observed_only`). **A seed 42 não é independente** e
  toda a ablação v3.4/v3.4.1/v3.4.2 continua DEV, sem nada confirmatório.
- Os brutos v3.4 (`a8336bb`) e v3.4.1 (`db33079`) mantêm-se intactos e reportam-se como estão. A v3.4.2 corre num diretório e num ramo próprios.
- Os diagnósticos usaram só os dados de treino para comparar variantes: as 5 dobras de ajuste/validação da porta D1. O teste externo serviu
  apenas para explicar a descida já observada no piloto, nunca para escolher.
- E3 aplica-se de forma igual ao braço principal e aos controlos (permutado e grupos aleatórios). E4 não é ontológica, por isso aplica-se
  por igual a `o_soft_ll` (lado do Original) e ao AS-TREPAN.
- O código continua dataset-agnóstico.

## E3 — v3.4-a: thresholds dos literais conceituais calculados por irmão

**Diagnóstico** (`r_cm`, seed 42, 5 dobras da porta + ajuste final):

| | breast_cancer | digits |
|---|---|---|
| famílias aceites pela polaridade alinhada | 220 | 1 711 |
| irmãos ativos sem literal | 621 de 660 | 3 736 de 5 132 |
| famílias com < 2 literais, logo sem candidato | 220 de 220 | 1 377 |
| candidatos m-of-n gerados | 0 | 697 |

**Causa:** os thresholds vinham de `_candidate_literals` do Original, que só avalia as `max_features_per_node = 12` features de maior
prioridade em cada nó. O Reloaded trabalha na representação enriquecida (83 colunas no breast_cancer), e os irmãos OWL raramente estão nesse
top-12. Por isso o mecanismo quase nunca chegava à competição pela divisão. Os critérios da v3.4.1 não mostravam este problema.

**Nova regra** (`conceptual_mofn_thresholds="per_sibling"`):

- Para cada irmão ativo `x_j` de uma família aceite, o literal orientado (`x_j > t` se `e_j > 0`, `x_j ≤ t` se `e_j < 0`) escolhe-se pelo
  **mesmo procedimento** do Original, aplicado diretamente à coluna `j`:
  - limiares de fronteira entre classes (rótulos do oráculo no nó), senão pontos médios;
  - teto determinístico de 24 limiares;
  - `min_samples_leaf`;
  - score `_split_selection_score` de um literal simples;
  - desempate pelo menor threshold.
- Para uma feature do top do nó, dá exatamente o mesmo literal que o pool do Original. Há um teste que o verifica.
- O m-of-n resultante compete pelo mesmo score e passa pela mesma porta local EFSR e pela mesma porta D1. Nada mais muda.
- O padrão do classificador continua a ser `"original_pool"`. Com `conceptual_mofn=False` a opção não tem efeito.
- A auditoria regista `literals_missing` e `families_lt2_literals`.

## E4 — v3.4-b: a poda MDL nunca substitui uma subárvore por uma folha constante

**Diagnóstico** (digits, árvore O_soft, média das 5 dobras de treino da porta D1):

| variante | acc | fid (amostra do oráculo) | parâmetros lineares |
|---|---|---|---|
| árvore base | 0,8359 | 0,2765 | — |
| v3.4.1 (suporte + poda MDL) | 0,8203 | 0,2799 | 25 |
| suporte, poda só para folha linear | 0,8359 | 0,2766 | 25 |
| v3.4 (sem regra de suporte) | 0,8240 | 0,3035 | 1 014 |

**Causa:** a perda de accuracy da v3.4.1 vem só da poda para constantes (10 a 21 subárvores por dobra).
- A poda decide por bits de entropia cruzada face ao oráculo, medidos no pool, que é quase todo sintético.
- Com as folhas lineares bloqueadas pelo suporte, uma constante "paga" o custo dos testes mesmo quando estes separam bem as linhas reais.

As folhas logísticas binárias nas 2 classes mais prováveis (top-2) foram também avaliadas e **não** recuperam o ganho de fidelidade. Não entram.

**Nova regra** (`SparseLeafMDL(prune_to_constant=False)`):

- Uma subárvore só é substituída se a melhor folha nas suas linhas for **linear** e `MDL ≤ Σ custo(filhos) + L(teste)`.
- Nunca é substituída por uma folha constante, e a árvore base mantém os seus testes.
- Aplica-se também ao binário.
- A auditoria regista `constant_prunes_blocked`.
- O padrão da classe continua `True` (comportamento v3.4/v3.4.1).

**Expectativa honesta** (fixada antes de correr): em multiclasse com suporte real mínimo, a v3.4-b deve ficar quase inerte (O_soft+LL ≈ O_soft).
E4 remove o dano observado, mas não cria ganho.

## Validação antes das 20 unidades

Piloto v3.4.2 na seed 42, só com digits e breast_cancer, em duas verificações.

**Verificação mecânica** (é a única condição para avançar):

- 0 alterações com as flags desligadas;
- controlos com o mesmo procedimento;
- a v3.4-a gera candidatos em todos os datasets com famílias aceites (`families_lt2_literals` perto de 0);
- O_soft+LL sem folhas constantes criadas pela poda.

**Desempenho:** é observado e reportado, mas não serve de critério para avançar.

Seguem-se as 20 unidades (5 seeds × 4 datasets, **incluindo de novo a seed 42**), com commit automático por unidade.
