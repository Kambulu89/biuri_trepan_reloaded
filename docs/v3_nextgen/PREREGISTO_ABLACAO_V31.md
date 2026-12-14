# v3.1 — pré-registo da ablação curta em DEV

Estado: **APROVADO** pelo utilizador (2026-12-14), antes de qualquer execução com a v3.1 ligada. Rascunho original: commit 0348445; as
alterações desde então limitam-se às decisões do utilizador (secção 6) e a uma nota de interpretação (secção 7) — nenhuma depende de resultados.
Base de código: `main` com #46 (λ por nó), #47 (GUI) e #48 (ganho híbrido). Manifest efetivo: v1. DEV já observado ⇒ **descritivo, nunca confirmatório**.

## 1. Pergunta

Separar dois ganhos, sempre com o mesmo oráculo congelado, a mesma partição e a mesma estrutura do tuning:
1. **ganho da destilação suave** (não ontológico): `O_soft − Original`;
2. **ganho ontológico sobre a destilação suave**: `R_soft v3.1 − O_soft` (o contraste que pode ser atribuído à ontologia, com controlo permutado).

## 2. Braços (executor do benchmark, subclasse como no A2/A5; nenhum ficheiro congelado alterado pelo executor)

| Braço | Definição |
|---|---|
| `C4.5` | C4.5 canónico (rótulos reais; baseline) |
| `Original` | TREPAN Original (η₀ = 0) — braço C do v1 |
| `O_soft(0,5)` / `O_soft(1,0)` | Original com ganho híbrido, η₀ ∈ {0,5; 1,0}, **n₀ = S_min** (`effective_min_sample_`) |
| `R_v2` | Reloaded + OWL real, configuração atual (braço E do v1) |
| `R_soft v3.1 (0,5)` / `(1,0)` | Reloaded + OWL real com `bounded` (λ_cap = 0,40, D-14), `depth_decay` (γ = 0,7, valor do ramo v2), ganho híbrido (mesmo η₀ e n₀ do `O_soft` correspondente) e **porta contra λ = 0** |
| `R_soft v3.1 perm (0,5)` / `(1,0)` | igual, com a OWL permutada (controlo negativo; braço F do v1) |

**Porta contra λ = 0 (só treino):** validação cruzada interna K = 3 nas linhas de treino; se a média de (accuracy interna + fidelidade interna) do
`R_soft v3.1` for menor do que a do mesmo modelo com λ = 0 (≡ `O_soft`, contrato verificado), o braço usa λ = 0. Regista-se a decisão por unidade.
O teste externo nunca entra.

Notas: o B1 (peso das `onto_*` por conteúdo) vive no extrator da GUI; no benchmark os pesos semânticos vêm do provider da OWL e não do prefixo,
por isso o B1 não é ablado aqui (fica para a ligação à GUI). As constantes λ_cap = 0,40, γ = 0,7, K = 3 e η₀ ∈ {0,5; 1,0} ficam fixadas por este
documento; não se ajustam depois de ver resultados.

## 3. Unidades

4 datasets DEV com ontologia (iris, wine, breast_cancer, digits) × 5 sementes mestras do v1 (42, 7, 123, 2024, 11) = **20 unidades**, **1 réplica do
extrator** (ablação curta). Todas reportadas; nenhuma excluída ou repetida. Se alguma camada mostrar ganho observado, confirmação com 5 réplicas (A5).
Custo: medir primeiro uma unidade por dataset (só tempo); estimativa grosseira 8–15 CPU-h, dominada pelo `digits` e pela porta (K = 3).

## 4. Medidas e contrastes

- Por braço e unidade, no teste: **accuracy** (principal), **fidelidade** ao MLP, **balanced accuracy**, **macro-F1**, **nós** e **profundidade**;
  consultas ao oráculo (linhas lógicas e físicas, incluindo a sonda da cache) e decisão da porta.
- Contrastes emparelhados por unidade, resumidos por dataset (unidade de inferência = dataset, n = 4):
  `O_soft − Original`, `R_soft v3.1 − O_soft`, `R_soft v3.1 − R_soft v3.1 perm`, `R_v2 − Original`, e cada braço − `C4.5`.
- Hierarquia conjunta por unidade (`core/hierarchy_contract.py`) para `R_soft v3.1` vs `O_soft` e `C4.5`.

## 5. Leitura (fixada antes de correr)

- **Camada suave útil** se `O_soft − Original` > 0 em média em accuracy **e** fidelidade nos 4 datasets.
- **Ganho ontológico observado** se `R_soft v3.1 − O_soft` > 0 em accuracy **e** fidelidade em média **e** `R_soft v3.1` > `R_soft v3.1 perm` nas duas.
  Melhorar uma métrica à custa da outra é `TRADEOFF_*`, não sucesso. Balanced accuracy e macro-F1 reportam-se sempre ao lado; não decidem.
- Estados `observed_only` (DEV). Nenhuma superioridade se declara daqui; um ganho observado só justifica a confirmação com 5 réplicas e, depois, a
  campanha confirmatória da D-14.
- **Proibido:** mudar braços, constantes, unidades ou leitura depois de ver resultados.

## 6. Decisões do utilizador na aprovação (vinculativas)

1. **B1 fora desta ablação** (testado depois, na GUI, onde vive o peso das `onto_*` por conteúdo).
2. **γ = 0,7** para o `depth_decay`.
3. **Critério primário estrito mantido** (secção 5: accuracy **e** fidelidade em conjunto, e `R_soft v3.1` > `R_soft v3.1 perm`), mas a tabela final
   reporta **sempre lado a lado** balanced accuracy, macro-F1, nós e profundidade (leitura secundária transparente; não decide).
4. **n₀ = S_min** (`hybrid_gain_n0=None` ⇒ `effective_min_sample_`), η₀ ∈ {0,5; 1,0}.
5. Ordem: medir primeiro **1 unidade por dataset** (só tempo, semente 42) e comparar com a estimativa de 8–15 CPU-h antes de lançar as 20 unidades.

## 7. Nota de interpretação (antes de qualquer resultado)

«O mesmo modelo com λ = 0» na porta (secção 2) lê-se literalmente: o **mesmo** braço R_soft (mesma representação enriquecida, projetor, oráculo,
η₀, n₀ e estrutura) com `semantic_lambda = 0`, i.e. só o contributo semântico do score/λ desligado. A equivalência `λ₀ = 0 ⇒ R_soft ≡ O_soft`
(contrato testado em `tests/test_v31_hybrid_gain.py`) vale **no mesmo espaço de features**; como o R_soft (tal como o braço E) vive no espaço
enriquecido, o modelo de λ = 0 da porta não é o braço `O_soft` (espaço original). O contraste `R_soft v3.1 − O_soft` da secção 4 mede o ganho
ontológico total (representação + score); a porta só decide λ. Implementação: `validation/benchmark/run_v31.py` (consultas da porta contabilizadas
no FrozenOracle em âmbitos `gate::…`; unidade falha se algum braço pré-registado não correr).
