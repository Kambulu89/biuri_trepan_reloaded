# v3.4 — pré-registo da ablação em DEV

Estado: decisões **D1–D3 APROVADAS** pelo utilizador (2026-12-15), com os dois cuidados técnicos (multiclasse/contagem de parâmetros e consultas
da v3.4-b com `oracle_cache`; amostra de fidelidade da porta gerada só a partir da dobra de ajuste). As constantes técnicas de §2.1–2.2 são a
concretização proposta; ficam **fixadas antes de qualquer execução das 20 unidades** (a medição de tempo de 1 unidade por dataset não as altera).
Base: `main` `1f1dd67` (inclui v3.2, PR #53) e brutos v3.2 (`docs/evidence/v32_ablacao/`). Plano de origem: `PLANO_AS_TREPAN_V3.md` §v3.4.
DEV já observado ⇒ **descritivo (`observed_only`), nunca confirmatório**.

## 0. Prioridade e o que não muda

- **Foco:** maximizar a **fidelidade a um MLP forte** com uma árvore que o explica sem o ultrapassar por construção: nenhum mecanismo da v3.4 vê
  `y_real` (a v3.3, ancoragem em rótulos reais, fica adiada). `TR ≤ MLP` é consequência do alvo (só o oráculo), não uma restrição imposta;
  a accuracy no teste reporta-se como sai.
- **Critério de aceitação inalterado (CLAUDE.md §2):** hierarquia conjunta (accuracy **e** fidelidade). Subir só a fidelidade ⇒ `TRADEOFF`.
- Baselines congelados (Original canónico, C4.5, MLP/FrozenOracle). Ficheiros congelados só recebem flags desligadas por omissão; com elas
  desligadas o resultado é **igual bit a bit** à `main` (prova A1: 5 unidades × 6 braços × 37 campos, como na v3.2).

## 1. Perguntas

1. **v3.4-a (ontológico, Nível 1):** os m-of-n conceituais (irmãos OWL que passam a verificação de polaridade) dão ganho conjunto sobre o
   Original equivalente **e** sobre os controlos ontologia permutada e grupos aleatórios? Reduzem nós/profundidade?
   `R+cm − O_soft`, `R+cm − perm`, `R+cm − rand`.
2. **v3.4-b (não ontológico):** as folhas lineares esparsas sob MDL, ajustadas só às probabilidades do oráculo, sobem a fidelidade e
   compactam a árvore? `O_soft+LL − O_soft`.
3. **AS-TREPAN (algoritmo distinto = R+cm+LL):** como fica face a `O_soft+LL` (parte ontológica), ao Original canónico, ao C4.5 e ao MLP?
   Nunca conta como ganho da ontologia nem entra na cadeia U1–U5 do Reloaded.
4. **Porta D1 (descritivo):** com a fidelidade medida fora das linhas de treino, a porta distingue fidelidade de accuracy? (`R` v3.4 vs `R` v3.2.)

## 2. Decisões aprovadas (constantes fixadas; não se ajustam depois de ver resultados)

| # | Decisão |
|---|---|
| D1 | **Porta P1–P3 da v3.2 (K = 5, t = 2,132, aritmética exata, z ≥ 2 só no treino), com a fidelidade medida numa amostra do oráculo fora das linhas de treino.** Em cada dobra k: `S_k` = `5·n_val` pontos sorteados (sem restrições) do `FeatureDistributionModel` do TREPAN ajustado **só às linhas `train_fold` da dobra** (`random_state` derivado de `(semente, k)`); nunca usa `val_fold` nem o teste. `S_k` é rotulado pelo **FrozenOracle** (âmbito `gate::<braço>::fidsample::k<k>`, contabilizado). `acc` = linhas reais `val_fold` (rótulos reais); `fid` = concordância com o oráculo em `S_k`. `Δ_k = Δacc_k + Δfid_k`; Δacc e Δfid registam-se em separado. Justificação: na v3.2, em breast_cancer e wine, `acc == fid` em 410/410 avaliações (o MLP reproduz os rótulos nas linhas de treino), logo a porta não media fidelidade. |
| D2 | **Base sem fronteira:** a fronteira da v3.2 deu `TRADEOFF` ⇒ pela regra pré-registada fica desligada. A v3.4 assenta em `O_soft` / `R` (η₀ = 1, n₀ = S_min; λ_cap = 0,40 `bounded`; `depth_decay` γ = 0,7). |
| D3 | **v3.4-b como invólucro pós-ajuste** num módulo novo (`core/sparse_leaf_mdl.py`), sem tocar em `trepan_original.py`/`trepan_reloaded_historical.py`. Aplica-se igual ao Original e ao Reloaded. |

### 2.1 v3.4-a — m-of-n conceituais com polaridade (flag `conceptual_mofn=False`)

- Só com ontologia efetiva e λ > 0, em `TrepanReloadedClassifier._best_mofn`; os candidatos entram na mesma lista que os candidatos guiados
  pela ontologia já existentes e passam pela mesma porta local EFSR.
- Por nó, para cada conceito pai OWL (grupo ≠ vazio/`general`/`none`) com ≥ 2 features: `polarity_check(X_nó, y_nó, irmãos)` com
  `PolarityConfig` por omissão (≥ 80 % do peso com o mesmo sinal, |e| ≥ 0,05, sinal estável em ≥ 90 % de 200 bootstraps, IG(agregado) ≥ max IG − 0,01).
  `y_nó` = rótulos do **oráculo** na amostra do nó (nunca `y_real`). O bootstrap usa um rng próprio (semente derivada de `random_state` e do
  conjunto de irmãos); o rng do TREPAN não é tocado.
- Aceite ⇒ irmãos ordenados por |e| (no máximo `max_n`); para cada irmão, o literal de melhor pontuação dessa feature **orientado para a
  classe-alvo c\*** (`>` se e > 0, `≤` se e < 0); candidatos `m-of-n` para m = 1…n, pontuados por `_split_selection_score` (o mesmo de todos os
  candidatos) e sujeitos a `min_samples_leaf`.
- Auditoria: nós avaliados, grupos testados/aceites, motivos de rejeição, candidatos gerados e vencedores.
- Controlos: ontologia permutada (braço F) e **grupos aleatórios** só no m-of-n conceitual (`conceptual_mofn_groups`; G = nº de grupos da OWL,
  atribuição uniforme por semente, como na v3.2).

### 2.2 v3.4-b — folhas lineares esparsas sob MDL (AS-TREPAN; invólucro `SparseLeafMDL`)

- **Dados:** o conjunto de todas as linhas que o TREPAN guardou na árvore (linhas reais da raiz ∪ consultas de todos os nós), sem duplicados,
  encaminhadas pela árvore até às folhas. **Alvo = `predict_proba` do oráculo** (nunca `y_real`), pedido através de `CachedOracle`
  (`core/oracle_cache.py`) dentro do âmbito do braço no FrozenOracle ⇒ consultas contabilizadas; registam-se linhas lógicas e físicas.
  Não se sorteiam pontos novos.
- **Classes efetivas por nó:** `K_eff` = classes com probabilidade média do oráculo ≥ 0,01 nas linhas do nó (as restantes têm probabilidade 0
  no modelo do nó). `K_eff = 1` ⇒ só folha constante.
- **Modelo de folha:** regressão logística multinomial (softmax com classe de referência ⇒ exatamente `(K_eff − 1)·(k + 1)` parâmetros livres;
  binário: `k + 1`) com **k ∈ {1, 2} variáveis** padronizadas no nó, ajustada por máxima verosimilhança às probabilidades do oráculo
  (entropia cruzada suave; L-BFGS; ridge 10⁻⁴ só para estabilidade numérica). Esparsidade por **cardinalidade escolhida por MDL** (L0) em
  vez de penalização L1: o número de parâmetros não nulos é exato e é o que se conta em bits. Pré-seleção: as 8 features com maior
  `max_c |corr(x_j, p_c)|` no nó; k = 1 escolhe a melhor; k = 2 acrescenta a melhor segunda.
- **MDL (bits):** `L(modelo) = n_par·½·log₂ n + k·log₂ d + 1`; `L(dados|modelo)` = entropia cruzada **fora da dobra** (K = 3 dobras
  determinísticas nas linhas do nó) em bits. Folha constante: `n_par = K_eff − 1`, k = 0, distribuição = média das probabilidades do oráculo
  nas dobras de ajuste. Linear só se `n ≥ 10·n_par` e MDL linear < MDL constante.
- **Poda MDL de baixo para cima:** um nó interno cujos filhos já são folhas é substituído pela melhor folha (constante ou linear) nas suas linhas
  se `MDL(folha) ≤ Σ MDL(filhos) + L(teste)`, com `L(teste) = 1 + log₂(n_lit) + Σ_lit (log₂ d + log₂ n + 1)`. Repete até não haver mudança.
- **Previsão:** encaminhamento pela árvore podada; folha linear ⇒ `argmax` do softmax nas classes efetivas; folha **não alterada** ⇒ a
  distribuição original da folha do TREPAN (se nada for aceite, as previsões são idênticas às da árvore base — testado).
- Complexidade reportada: nós e profundidade da árvore podada, nº de folhas lineares, nº total de parâmetros não nulos.

## 3. Braços

| Braço | Definição | Alternativa da porta |
|---|---|---|
| `MLP`, `C4.5`, `Original`, `R_v2` | braços A, B, C, E do v1, inalterados | — |
| `O_soft` | Original + ganho híbrido (η₀ = 1, n₀ = S_min) | — |
| `O_soft+LL` | `O_soft` + folhas lineares MDL (v3.4-b) | — |
| `R` | R_soft (OWL real) + P3 + porta D1 | `O_soft` |
| `R+cm` | `R` + m-of-n conceituais (**braço principal da v3.4-a**) | `O_soft` |
| `R+cm perm` | igual, ontologia permutada | `O_soft` |
| `R+cm rand` | igual, grupos aleatórios no m-of-n conceitual | `O_soft` |
| `AS-TREPAN` | `R+cm` + folhas lineares MDL (algoritmo híbrido distinto) | `O_soft+LL` |

Cada Reloaded difere da sua alternativa só no que é ontológico (ganho híbrido e folhas lineares iguais dos dois lados).

## 4. Unidades e execução

As mesmas 20 unidades da v3.1/v3.2 (iris, wine, breast_cancer, digits × 42, 7, 123, 2024, 11); 1 réplica do extrator; todas reportadas, nenhuma
excluída ou repetida. Ordem: (1) equivalência A1 com as flags desligadas + suíte completa; (2) **tempo de 1 unidade por dataset (semente 42) antes
das 20**; (3) 20 unidades a partir de um commit fixo; (4) brutos imutáveis em `docs/evidence/`; relatório só dos brutos (`report_v34`).

## 5. Leitura (fixada antes de correr; médias entre datasets dos contrastes emparelhados por unidade)

- **v3.4-a — ganho ontológico observado** ⇔ `R+cm` > `O_soft`, > `perm` **e** > `rand`, em accuracy **e** fidelidade. Só uma ⇒ `TRADEOFF`.
  Compactação (nós, profundidade) reporta-se ao lado.
- **v3.4-b útil** ⇔ `O_soft+LL − O_soft` > 0 em accuracy **e** fidelidade; fidelidade ↑ com accuracy ↓ ⇒ `TRADEOFF` (registado como tal, mesmo
  sendo a fidelidade a prioridade).
- **AS-TREPAN:** Nível 1 = `AS-TREPAN` vs `O_soft+LL`; Nível 2 = vs Original canónico e C4.5 (`evaluate_global`); distância ao MLP em accuracy.
- **Porta D1:** contagens de decisões e `mean_delta_acc` vs `mean_delta_fid` por dataset.
- BA, macro-F1, nós, profundidade, parâmetros não nulos e consultas (lógicas/físicas) reportam-se sempre; não decidem.
- `HIERARCHY_INFEASIBLE` reporta-se, não se corrige. Nota já conhecida: no iris o C4.5 (0,958) supera o próprio MLP (0,937) em accuracy.
- Tudo `observed_only` (DEV).

## 6. Proibições

Mudar braços, constantes, unidades ou leitura depois de ver resultados; usar o teste externo na porta ou na v3.4-b; usar `y_real` em qualquer
mecanismo da v3.4; editar as ontologias DEV; alterar os baselines congelados.
