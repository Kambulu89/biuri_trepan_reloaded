# v3.2 — pré-registo da ablação em DEV

Estado: **APROVADO** pelo utilizador (2026-12-15): decisões D-a a D-e de `DESENHO_V32.md`, antes de qualquer execução da v3.2.
Base: diagnóstico da v3.1 (`DESENHO_V32.md`, `docs/evidence/v31_ablacao_diagnostico/`) e brutos v3.1 (`docs/evidence/v31_ablacao/`).
Implementação: ramo `feat/v3.2-fronteira` (`core/boundary_sampling.py`, `core/v32_options.py`, `validation/benchmark/run_v32.py`,
`validation/benchmark/report_v32.py`). DEV já observado ⇒ **descritivo (`observed_only`), nunca confirmatório**.

## 1. Perguntas

1. **Fronteira (não ontológica):** as consultas perto da fronteira do oráculo melhoram o Original equivalente? `O_soft+bnd − O_soft`.
2. **Segurança da ligação semântica (P1–P3):** o Reloaded deixa de perder para o Original equivalente? `R − O_soft`.
3. **Ganho ontológico (Nível 1):** a covariância local por blocos de grupo OWL acrescenta ganho conjunto (accuracy **e** fidelidade) sobre o
   Original equivalente, **e** sobre os controlos ontologia permutada e grupos aleatórios? `R+bnd+grp − O_soft+bnd`, `− perm`, `− rand`.

## 2. Decisões aprovadas (constantes fixadas; não se ajustam depois de ver resultados)

| # | Decisão |
|---|---|
| D-a | **P1:** a alternativa da porta é o **Original equivalente no espaço original** (`O_soft`, ou `O_soft+bnd` para os braços com fronteira); rejeitado ⇒ saída idêntica a essa alternativa (estado S2). **P2:** K = 5 dobras internas (só treino); Δ_k = (acc + fid)_R − (acc + fid)_alternativa; aceita o Reloaded sse `média(Δ) − t(0,95; 4)·EP > 0`, t = 2,132, EP = desvio-padrão amostral/√5, decisão em aritmética exata. Δacc e Δfid registam-se em separado nos brutos, além de Δ. |
| D-b | **P3:** elegibilidade `z(O, D) ≥ 2` (Spearman, 200 permutações, só linhas de treino e features originais). z < 2 ⇒ saída = alternativa, sem porta (sem gastar consultas). |
| D-c | Ontologias DEV intactas (sem edições pós-hoc). A projeção no domínio OWL (B4) não tem efeito em DEV (nenhuma declara domínios) e mede-se só na UTI e nos confirmatórios que declarem limites. |
| D-d | A amostragem de fronteira (não ontológica) aplica-se **também ao Original** (`O_soft+bnd`); `boundary_query_fraction = 0` por omissão (Original histórico bit a bit). O único mecanismo ontológico novo é a máscara de covariância por grupo OWL. |
| D-e | η₀ = 1,0 e n₀ = S_min em todos os braços com ganho híbrido. **Hipótese** escolhida depois de ver DEV; a confirmar nos datasets confirmatórios. |

Constantes da fronteira: ρ = 0,25 das consultas de cada nó (substituem parte do sorteio normal; orçamento total inalterado), âncoras = 20 % das linhas
reais do nó de menor margem `p₁ − p₂` do oráculo, k = min(20, n_nó − 1) vizinhos para a covariância local, ajuste das colunas discretas a valores
observados, projeção (Reloaded) e filtro das restrições do caminho; linhas rejeitadas são completadas pelo sorteio normal. Herdadas da v3.1:
`bounded` λ_cap = 0,40, `depth_decay` γ = 0,7.

## 3. Braços

| Braço | Definição | Alternativa da porta |
|---|---|---|
| `C4.5`, `Original`, `MLP`, `R_v2` | braços B, C, A, E do v1, inalterados | — |
| `O_soft` | Original + ganho híbrido (η₀ = 1, n₀ = S_min) | — |
| `O_soft+bnd` | `O_soft` + fronteira | — |
| `R` | R_soft v3.1 (OWL real) + P3 + porta P1/P2 | `O_soft` |
| `R+bnd` | `R` + fronteira | `O_soft+bnd` |
| `R+bnd+grp` | `R+bnd` + covariância por blocos de grupo OWL (**braço principal**) | `O_soft+bnd` |
| `R+bnd+grp perm` | igual, ontologia permutada (P3 calcula z com os grupos permutados) | `O_soft+bnd` |
| `R+bnd+grp rand` | igual, grupos aleatórios na covariância (G = nº de grupos da OWL, atribuição uniforme por semente) | `O_soft+bnd` |

Cada Reloaded difere da sua alternativa só no que é ontológico (ganho híbrido e fronteira iguais; verificado em `tests/test_v32_executor.py`).

## 4. Unidades e execução

As mesmas 20 unidades da v3.1: iris, wine, breast_cancer, digits × sementes 42, 7, 123, 2024, 11; 1 réplica do extrator. Todas reportadas; nenhuma
excluída ou repetida. Ordem: (1) equivalência com as flags desligadas; (2) **tempo de 1 unidade por dataset (semente 42) antes das 20**; (3) 20
unidades num diretório novo, a partir de um commit fixo; (4) brutos imutáveis em `docs/evidence/`; relatório só dos brutos (`report_v32`).

## 5. Leitura (fixada antes de correr; médias entre datasets dos contrastes emparelhados por unidade)

- **Fronteira útil** ⇔ `O_soft+bnd − O_soft` > 0 em accuracy **e** fidelidade.
- **P1–P3 sem dano** ⇔ `R − O_soft` ≥ 0 em accuracy **e** fidelidade (não-inferioridade descritiva, não superioridade).
- **Ganho ontológico observado** ⇔ `R+bnd+grp` > `O_soft+bnd`, > `perm` **e** > `rand`, em accuracy **e** fidelidade. Melhorar só uma ⇒ `TRADEOFF`.
- Hierarquia: Nível 1 = `R+bnd+grp` vs `O_soft+bnd` (`evaluate_direct_gain`); Nível 2 = `R+bnd+grp` vs Original **canónico** e C4.5
  (`evaluate_global`). Unidades `HIERARCHY_INFEASIBLE` reportam-se, não se corrigem.
- BA, macro-F1, nós e profundidade reportam-se sempre ao lado; não decidem.
- Qualquer resultado é `observed_only` (DEV). Um ganho observado só passa a «sustentado» com os datasets confirmatórios e as réplicas A5.

## 6. Hipótese registada para o D1 (não testada por esta ablação)

Com λ = 0, o Reloaded descarta o `query_projector`: no espaço enriquecido, as consultas do sorteio normal deixam de ter as colunas derivadas
recompostas a partir das originais. Isto pode explicar parte da queda do wine com λ = 0 na v3.1. A P1 evita o problema (a alternativa vive no
espaço original); a hipótese fica registada para investigação separada.

## 7. Proibições

Mudar braços, constantes, unidades ou leitura depois de ver resultados; usar o teste externo na porta; editar as ontologias DEV; alterar os
baselines congelados.
