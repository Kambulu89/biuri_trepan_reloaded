# Emenda v3.4.1 ao pré-registo da ablação v3.4

Estado: **decidida pelo utilizador em 2026-12-15, depois de observar o piloto DEV da seed 42** (4 unidades, código `a8336bb`).
Documento de base: `PREREGISTO_ABLACAO_V34.md`, que não é alterado. Esta emenda substitui-o só nos dois pontos abaixo.

## Transparência

- A emenda foi motivada por resultados já observados (seed 42, `observed_only`). Logo, **a seed 42 não é independente desta decisão**.
  Toda a ablação v3.4/v3.4.1 é DEV e nada nela é confirmatório.
- Os brutos v3.4 da seed 42 (`a8336bb`) mantêm-se intactos e são reportados como estão. A v3.4.1 corre num diretório e num ramo próprios.
- As duas alterações aplicam-se de forma igual ao braço principal e aos controlos (permutado e grupos aleatórios). A alteração das folhas
  lineares, que não é ontológica, aplica-se também ao lado do Original (`o_soft_ll`).
- O código continua dataset-agnóstico: `K` = nº de classes do oráculo, um valor lido dos dados.

## E1 — v3.4-a: polaridade ALINHADA (`conceptual_mofn_rule="aligned"`)

Observação no piloto: 425 de 426 famílias foram rejeitadas. Primeiro motivo de rejeição:

- 285 × polaridade mista;
- 139 × `min|e_i| < 0,05` sobre TODOS os irmãos;
- 1 × bootstrap.

Nova regra, `core/semantic_polarity.aligned_polarity_check`, avaliada nas linhas do nó e com rótulos do oráculo:

1. **Irmãos ativos:** os que têm `|e_i| ≥ eps = 0,05`. Exigem-se pelo menos 2. Um irmão fraco é excluído e não chumba a família.
2. **Orientação:** cada literal é orientado pelo **seu próprio sinal** face a `c*` (`x > t` se `e_i > 0`, `x ≤ t` se `e_i < 0`).
   - A estabilidade bootstrap é medida sobre essa orientação: sinal de cada ativo estável em `≥ 90%` de 200 reamostragens.
   - A quota de sinal (`share_min`) deixa de se aplicar.
3. **Sem perda de informação** (mantém-se da v3.4): `IG(Σ_ativos sign(e_i)·z_i) ≥ max_i IG(x_i) − tau`, com tau = 0,01.

A definição de `c*` e `e_i` não muda. Os literais do m-of-n vêm dos irmãos ativos, no máximo `max_n`, por `|e_i|` decrescente.
A auditoria passa a registar **todos** os motivos de rejeição, além do primeiro, bem como o nº de irmãos ativos e de irmãos testados.

`polarity_check` (v3.4) não muda. O padrão do classificador continua a ser `"coherent"`. Com `conceptual_mofn=False` a regra não tem efeito.

## E2 — v3.4-b: suporte real mínimo em multiclasse

Observação no piloto (digits): 931 parâmetros em 61 folhas lineares (O_soft+LL) e 1081 em 68 (AS-TREPAN).

- O requisito da v3.4 (`n ≥ 10·n_par`) conta as linhas do pool. Esse pool soma as linhas reais e as consultas sintéticas ao oráculo.
- Por isso, uma folha com milhares de consultas pode ter muito poucas linhas reais. No breast_cancer houve uma folha linear com 4 296 linhas
  de pool e só 5 reais.

Nova regra (`SparseLeafMDL(min_real_rows_floor=30, min_real_rows_per_class=10)`):

- Com `K > 2` classes no oráculo, uma folha **ou subárvore** (poda) só recebe modelo linear se o nó tiver
  `≥ max(30, 10·K)` linhas **reais** de treino. As consultas sintéticas não contam.
- Os requisitos da v3.4 mantêm-se (`n ≥ 10·n_par` no pool, MDL).
- Binário (`K = 2`): sem alteração.

## Validação antes das 20 unidades

Piloto v3.4.1 na seed 42, só com digits e breast_cancer, em duas verificações.

**Verificação mecânica** (é a única condição para avançar):

- 0 alterações com a flag desligada;
- controlos com a mesma regra;
- a v3.4-a gera candidatos;
- os parâmetros lineares do digits ficam limitados pela regra.

**Desempenho:** é observado e reportado, mas não serve de critério para avançar.

Seguem-se as 20 unidades (5 seeds × 4 datasets, **incluindo de novo a seed 42**), com commit automático por unidade.
