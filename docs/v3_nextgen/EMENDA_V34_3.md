# Emenda v3.4.3 ao pré-registo da ablação v3.4 — folhas lineares desligadas em desequilíbrio (Opção B)

Estado: **decidida pelo utilizador em 2026-12-18, ANTES de qualquer implementação ou corrida com esta regra.**
- Documentos de base, que não são alterados: `PREREGISTO_ABLACAO_V34.md`, `EMENDA_V34_1.md` e `EMENDA_V34_2.md`. E1–E4 mantêm-se.
- Diagnóstico e alternativas consideradas: `PROPOSTA_V343_DESEQUILIBRIO.md`.

## Transparência
- **Origem:** a emenda foi motivada por um teste exploratório na GUI, num dataset do utilizador desequilibrado 4,4:1 (nenhum dataset DEV
  nem CONFIRM). Foi também motivada por um diagnóstico em sintéticos genéricos: 6 configurações desequilibradas e 2 equilibradas.
- **Variantes:** as três variantes (A/B/C) foram comparadas **nos mesmos sintéticos** que mostraram o problema. Esses sintéticos não são
  evidência confirmatória, e a escolha é `observed_only`.
- **Datasets CONFIRM:** nenhum foi visto nem usado nesta decisão.
- **Camada:** a regra é **não ontológica**. Aplica-se por igual a `o_soft_ll` (lado do Original) e ao AS-TREPAN, através do mesmo invólucro
  `make_sparse_leaf()`.
- **Brutos:** os da v3.4, v3.4.1 e v3.4.2 mantêm-se intactos.

## E5 — sem folhas lineares quando o Oracle prevê classes muito desequilibradas
**Medida.** `r` = razão entre a classe mais prevista e a menos prevista pelo **Oracle** (argmax de `predict_proba`) nas linhas REAIS de
treino da árvore. A contagem é feita com as linhas repetidas tal como aparecem.
- Só entram as classes previstas pelo menos uma vez. Se o Oracle prevê uma única classe, `r = 1`: a árvore prevê essa classe de qualquer forma.
- As probabilidades vêm das que o invólucro **já pede** ao Oracle para o seu conjunto de linhas, que inclui as linhas reais. Não há
  consultas novas, e o invólucro continua a **nunca** ver rótulos reais.

**Regra.** `SparseLeafMDL(disable_linear_if_imbalance=3.0)`: se `r ≥ 3`, nenhuma folha fica linear e nada é podado, e o invólucro devolve a
árvore base intacta. Por isso O_soft+LL ≡ O_soft e o AS-TREPAN ≡ R_soft + m-of-n conceituais, com a porta D1 contra O_soft+LL ≡ O_soft.
- O limiar 3 é o mesmo do Oracle `factory_balanced` (`core/mlp_balanced.DEFAULT_THRESHOLD`) e é global: nunca é escolhido por dataset.
- Com `r < 3`, o invólucro é **exatamente** o da v3.4.2.
- Omissão do parâmetro (`None`) = comportamento anterior. Só o executor v3.4.3 e o modo AS-TREPAN da GUI (que usam `make_sparse_leaf()`)
  ativam a regra.

**Auditoria.** Cada braço com invólucro passa a reportar:
- `ll_imbalance_ratio_oracle_train`, com o valor de `r`;
- `ll_linear_disabled_by_imbalance`, com a decisão.

## O que NÃO muda
- **Porta D1:** o critério continua Δacc + Δfid. A BA continua apenas reportada, porque o `CLAUDE.md` a trata como métrica complementar.
- **Restante:** P3, E1–E4, o Oracle, os baselines e o tuning estrutural.

## Verificação (critérios mecânicos, fixados antes de correr)
1. **Equivalência DEV.**
   - Os 4 datasets DEV (iris, wine, breast_cancer e digits) têm `r < 3` (breast_cancer ≈ 1,7:1).
   - Com a v3.4.3, as unidades seed 42 dos 4 datasets têm de dar brutos **idênticos** aos da campanha v3.4.2 em todos os campos científicos.
   - Diferenças permitidas: só os campos novos de auditoria, a versão do executor e os tempos.
   - Assim, as 20 unidades v3.4.2 continuam válidas para a v3.4.3 sem nova campanha. Se algum campo científico diferir, a emenda falha e não
     entra.
2. **Testes de contrato.**
   - Com `r ≥ 3`, a previsão é igual à da árvore base e não há folhas lineares nem poda.
   - Com `r < 3`, o resultado é idêntico ao do `SparseLeafMDL` da v3.4.2.
   - Não há consultas adicionais ao Oracle.
   - A regra é ativada automaticamente no modo AS-TREPAN da GUI.
