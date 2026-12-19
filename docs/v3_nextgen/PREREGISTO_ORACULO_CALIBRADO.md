# Pré-registo — Oracles opcionais `factory_balanced_calibrated` (O1) e `optimized_acc` (O2)

Estado: **aprovado pelo utilizador em 2026-12-19, ANTES de qualquer implementação ou corrida destes Oracles.**
Âmbito: modo AS-TREPAN da GUI (`core/as_trepan.oracle_builder`) e, opcionalmente, o executor v3.4 (`--oracle`). Os Oracles existentes
(`factory`, `factory_balanced`, `optimized`), o C4.5, o Trepan-Original e o tuning estrutural **não mudam**.

## Transparência
- **Origem:** teste exploratório na GUI (iris e um dataset clínico do utilizador desequilibrado, «UTI»). Nenhum dataset CONFIRM foi visto.
- **Auditoria que motivou o pré-registo** (seed 42, partição exata da GUI; brutos fora do repositório, `observed_only`):
  - iris: MLP 92,1 vs C4.5 94,7 = **1 linha de teste** (38 linhas); a semente do MLP sozinha dá 86,8–97,4. Nenhuma configuração muda
    o resultado ⇒ **não** motiva alterações.
  - Com ≥ 500 linhas de treino o perfil adaptativo passa a `adam` + early stopping; em german_credit o `optimized` ficou com accuracy 61,2 e
    BA 44,9 (factory 71,6; C4.5 75,2).
  - `factory_balanced` sobre-amostra **antes** de escolher o perfil: o n aumentado pode trocar `lbfgs` por `adam` + early stopping, cuja
    validação interna passa a conter cópias de linhas de treino (limitação já registada em `core/mlp_balanced.py`).
  - O MLP treinado com classes 1:1 assume priors uniformes. Em `synthetic_imbalanced_mixed` (≈ 4:1) a correção de prior deu accuracy
    86,7 → 89,0 e BA 79,4 → 79,1. **Este dataset e german_credit ficam excluídos da avaliação abaixo, porque já foram vistos.**
- **Camada:** O1 e O2 são **não ontológicos**. O Oracle é congelado e consultado por **todos** os braços (Original, O_soft+LL, AS-TREPAN, C4.5
  só para comparação); nunca só pelo Reloaded. Não há nada por dataset: limiares e grelhas são globais e fixados aqui.

## O1 — `factory_balanced_calibrated`
1. `r_train` = razão maioritária/minoritária dos rótulos de **treino** (`core.mlp_balanced.imbalance_ratio`). Se `r_train < 3`
   (`DEFAULT_THRESHOLD`), o Oracle é **exatamente** o `factory` (mesmo objeto, mesmo `oracle_id`).
2. Se `r_train ≥ 3`:
   - **Perfil pelo n original.** Os hiperparâmetros do MLP (solver, camadas, `alpha`, early stopping) são os de
     `build_mlp_for_data(X_train, y_train)` com o treino **original**; só depois se ajusta o modelo ao treino sobre-amostrado
     (`balanced_resample`, a mesma semente). A sobre-amostragem deixa de poder trocar o solver.
   - **Correção de prior (Bayes, sem parâmetros).** `p_adj(c|x) ∝ p_bal(c|x) · π_train(c)`, com `π_train` = frequências das classes no treino
     original; renormalizado. `predict = argmax p_adj`. `predict_proba` devolve `p_adj` (é isto que as árvores consultam).
3. Sem nova informação: nada usa o teste nem os rótulos de validação externa; `π_train` vem só do treino.

## O2 — `optimized_acc`
- Grelha global: camadas `{(16,), (32,), (32,16), (64,32)}` × `alpha {1e-4, 1e-3, 1e-2, 1e-1, 1.0}` × solver `{perfil adaptativo, lbfgs}`
  (com n < 500 os dois solvers coincidem e as entradas repetidas contam uma vez).
- Seleção por **accuracy** média em CV interna estratificada de 3 folds (`core.benchmark.splits.inner_folds`, só treino), a métrica principal
  da hierarquia. Empate: menos parâmetros, depois menor `alpha`.
- Escalonamento dentro do `Pipeline` (como hoje). Modelo final reajustado a todo o treino com a configuração escolhida.

## Avaliação (fixada antes de correr)
**Grelha sintética genérica nova** (`make_classification`, nunca usada antes): `n ∈ {400, 1200}` × razão `{1:1, 4:1, 9:1}` ×
`K ∈ {2, 3}` × seeds `{101, 102, 103, 104, 105}` = 60 unidades.
- 20 informativas, 10 redundantes, 40 features, `class_sep = 1.5`, `flip_y = 0.03`.
- Com K = 3, a razão é entre a primeira classe e as restantes (pesos `[r, 1, 1]` normalizados).
- Partição: a do modo AS-TREPAN (holdout 25 %, a semente da unidade).
- Unidade de inferência = configuração (12); as seeds são réplicas.

**Primária (Oracle, teste usado uma só vez, só para reportar):**
- **O1 passa se**, nas configurações com razão ≥ 4:1:
  - a média de Δaccuracy face ao `factory_balanced` for > 0;
  - a média de ΔBA face ao `factory` for ≥ 0, ou seja, mantém o ganho de BA do equilíbrio.
- **O2 passa se:**
  - a média de Δaccuracy face ao `optimized` for > 0 nas configurações com n = 1200;
  - for ≥ 0 nas restantes.
- São reportadas todas as unidades e todas as métricas: accuracy, BA, macro-F1, precision macro e fidelidade das árvores. Nenhuma unidade é
  excluída.

**Secundária (hierarquia, `observed_only`):** `run_as_trepan` completo na seed 101 de cada uma das 12 configurações, com cada Oracle.
- Reportam-se os estados de `core/hierarchy_contract.evaluate_joint`.
- Não é critério de aceitação: o Oracle muda o MLP de referência de todos os braços, por isso não é um ganho ontológico (Nível 1).

## Equivalência e contratos (mecânicos)
1. **DEV:** iris, wine, breast_cancer e digits têm `r_train < 3`. Com O1, as unidades seed 42 dão brutos **idênticos** aos do `factory`
   (só mudam o nome do Oracle e os tempos).
2. **Testes:**
   - O1 com `r_train < 3` dá o mesmo modelo que o `factory`.
   - Com `r_train ≥ 3`:
     - o solver é o do n original;
     - `predict_proba` soma 1;
     - `argmax` corresponde à correção de prior;
     - nenhum dado de teste é usado.
   - O2 seleciona só com treino; para uma grelha fixa, a escolha é determinística para a semente.
   - O C4.5 e o Trepan-Original não dependem da opção escolhida, além do Oracle partilhado.
   - O verificador de agnosticismo passa.
3. Os Oracles existentes ficam inalterados, byte a byte, nos seus resultados.

## O que fica proibido
Ajustar o limiar 3, a grelha ou a métrica depois de ver os resultados da avaliação. Escolher O1/O2 por dataset. Usar o teste para escolher o
Oracle. Apresentar O1/O2 como ganho da ontologia. Se um critério falhar, o Oracle fica disponível apenas como opção exploratória, marcada
como tal, ou é retirado. Essa decisão cabe ao utilizador.
