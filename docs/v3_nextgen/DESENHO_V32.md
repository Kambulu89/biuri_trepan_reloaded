# v3.2 — diagnóstico da ablação v3.1 e desenho

Estado: **decisões D-a a D-e aprovadas** (2026-12-15); o pré-registo fechado é `PREREGISTO_ABLACAO_V32.md`. Nada aqui altera código, braços ou o pré-registo v3.1. Base: brutos imutáveis em `docs/evidence/v31_ablacao/raw/`
(20 unidades DEV, `observed_only`). Scripts e saídas do diagnóstico: `docs/evidence/v31_ablacao_diagnostico/`.
Nenhuma unidade foi re-executada; o `z(O, D)` foi calculado à parte, só nas linhas de **treino** de cada unidade (partições verificadas
iguais às dos brutos).

## 1. Diagnóstico (só a partir dos brutos)

### D1 — A queda do `R_soft` no wine não vem dos canais semânticos (λ)

Unidades em que a porta escolheu λ = 0 (`R_soft` = mesmo modelo com `semantic_lambda = 0`), comparadas com o `O_soft` do mesmo η₀:

| dataset | porta → λ=0 | Δacc vs O_soft | Δfid vs O_soft | porta → λ mantido | Δacc | Δfid |
|---|---|---|---|---|---|---|
| iris | 5 | −0,53 pp | −0,53 pp | 5 | −1,58 pp | +1,58 pp |
| wine | 4 | **−5,56 pp** | **−3,89 pp** | 6 | −6,30 pp | −2,59 pp |
| breast_cancer | 3 | +0,23 pp | −1,63 pp | 7 | 0,00 pp | −0,40 pp |
| digits | 7 | −0,70 pp | −0,89 pp | 3 | −2,89 pp | −2,67 pp |

- No wine a degradação **mantém-se com λ = 0**, e em 3 das 4 unidades a árvore final nem usa features enriquecidas. O que difere do `O_soft`
  é só `tree_space = enr`: a amostragem e as consultas são feitas no espaço enriquecido (com projeção para o oráculo). O `R_v2` (braço E, sem
  v3.1) também perde no wine (−2,67 pp vs Original), no mesmo espaço.
- **Conclusão:** a causa é a representação/amostragem no espaço enriquecido, não a ausência de margem na porta. Sem re-executar não se
  separa «colunas enriquecidas» de «trajetória de amostragem». Ressalva: no wine 1 instância de teste = 2,2 pp; −5,6 pp ≈ 2,5 instâncias
  por unidade (n = 4 unidades).

### D2 — A porta K = 3 decide dentro do ruído

| dataset | n_val por fold | decisões ≤ 1 instância de diferença | decisões com \|média\|/EP ≥ t(0,975; 2) = 4,30 |
|---|---|---|---|
| iris | ≈ 37 | 13/20 | 1/20 |
| wine | ≈ 44 | 11/20 | 1/20 |
| breast_cancer | ≈ 142 | 7/20 | 0/20 |
| digits | ≈ 449 | 1/20 | 0/20 |

78 das 80 decisões não se distinguem do ruído entre folds (40 × λ = 0, 40 × λ mantido). Uma margem (LCB) tornaria a porta estável, mas
**sozinha não resolve o D1**: as duas alternativas que a porta compara estão ambas no espaço enriquecido.

### D3 — Alinhamento `z(O, D)` (Spearman, 200 permutações, só treino)

| dataset | z real (5 sementes) | estado | z permutado |
|---|---|---|---|
| iris | −1,35 a −0,91 | **não alinhada** | igual ao real em 2 sementes (4 features em 2 grupos: a permutação reproduz a partição) |
| wine | 4,34 a 5,25 | alinhada | −0,98 a 1,20 |
| breast_cancer | 2,95 a 3,82 | alinhada | −1,21 a 1,36; **3,47 na semente 2024** (controlo negativo fraco) |
| digits | 6,52 a 7,05 | alinhada | −1,02 a 0,80 |

O wine, que é o dataset mais degradado, tem uma ontologia fortemente alinhada. `z ≥ 2` é um filtro de elegibilidade razoável (exclui o iris),
mas **não prevê benefício** e não teria evitado a queda do wine.

### D4 — A projeção no domínio OWL (B4) não faz nada nas 4 ontologias DEV

Nenhuma de `iris.owl`, `wine.owl`, `breast_cancer.owl` ou `digits.owl` declara `minInclusive`, `maxInclusive` ou `xsd:integer`. Sob *Open
World Assumption* a projeção só recorta limites declarados, por isso o componente ontológico da v3.2 tem **efeito nulo em DEV por construção**.
Acrescentar axiomas de domínio a estas ontologias agora seria alterar ontologias depois de ver resultados (proibido).

### D5 — Tamanho das árvores

O tamanho do TREPAN é governado pelo tuning estrutural congelado (`tree_max_nodes`, p. ex. 63 no wine). Reduzir o tamanho do Original
altera um baseline congelado (proibido). No Reloaded só se pode reduzir por mecanismos ontológicos (v3.4-a, m-of-n conceituais). A v3.2 pode
mudar o tamanho como efeito secundário, mas isso só se reporta, não é um objetivo.

## 2. Ressalvas sobre `O_soft(η₀ = 1,0, n₀ = S_min)` como base

- O estado é `observed_only` (DEV, n = 4 datasets). Não está «confirmado»: no iris a fidelidade desce 1,05 pp.
- η₀ = 1,0 foi escolhido depois de ver as métricas de teste DEV. Pode ser a base de desenvolvimento, mas tem de ficar **fixado no pré-registo
  v3.2 como hipótese**, antes de qualquer dataset confirmatório (o DEV já observado nunca é confirmatório).
- O `O_soft` não é ontológico, por isso existe dos dois lados (variante do Original e do Reloaded). O Nível 1 compara Reloaded vs `O_soft`
  equivalente; o Nível 2 continua a comparar com o Original canónico congelado.

## 3. Proposta de ajustes à ligação semântica (antes da v3.2)

- **P1 — fallback da porta = `O_soft` no espaço original** (em vez de λ = 0 no espaço enriquecido). O Reloaded só substitui o `O_soft` se a
  validação interna mostrar ganho; caso contrário a saída é a do `O_soft` (estado S2, equivalência integral). Ataca diretamente o D1.
  Muda a leitura do §7 do pré-registo v3.1, por isso vai num pré-registo novo.
- **P2 — margem estatística:** K = 5 (em vez de 3) e aceitação só se `média(Δ) − t(0,95; K−1)·EP > 0` sobre Δ = (acc + fid) por fold
  (t = 2,132). Empate ou evidência insuficiente → `O_soft`. Custo da porta ≈ ×1,7.
- **P3 — elegibilidade `z(O, D) ≥ 2`**, calculada só no treino. Com z < 2 a ontologia conta como não alinhada e a saída é o `O_soft` (S2).
  Genérico e barato; nos dados DEV excluiria o iris.
- **B1 (pesos de conteúdo):** fica fora até se medirem P1–P3. O D1 mostra que o dano não vem dos canais semânticos que o B1 pondera, por isso
  testa-se depois como braço isolado.

## 4. Desenho da v3.2

A v3.2 tem dois componentes, separados pela regra do §2b:

1. **Amostragem de fronteira (não ontológica)**
   - Uma fração ρ das consultas de cada nó substitui parte da amostragem normal; o total de consultas não aumenta.
   - Ponto de partida: as linhas reais do nó com margem baixa do oráculo (os 20 % de menor `|p₁ − p₂|`, a partir do `predict_proba` em cache).
   - Perturbação: ruído gaussiano com a covariância local, estimada com k = min(20, n_nó − 1) vizinhos reais.
   - Flag `boundary_query_fraction` (0 por omissão, o que mantém a equivalência). Proposta: ρ = 0,25.
   - Como não é ontológica, **aplica-se também ao Original**, na variante `O_soft+bnd`.
2. **Componente ontológico**
   - (a) Projeção das consultas geradas no domínio OWL declarado (B4).
   - (b) Covariância local restrita a blocos por grupo OWL (correlações só dentro de cada grupo). Controlos: grupos permutados e grupos
     aleatórios.
   - Por causa do D4, o (a) **só tem efeito em ontologias que declarem domínios**. Em DEV só o (b) é testável.

**Braços propostos:**

- Baselines: Original e C4.5.
- Base de desenvolvimento: `O_soft(1,0)`.
- Amostragem de fronteira sem ontologia: `O_soft+bnd`.
- Reloaded com P1–P3:
  - `R` (só P1–P3);
  - `R+bnd`;
  - `R+bnd+grp` (ontologia real);
  - `R+bnd+grp` com ontologia permutada;
  - `R+bnd+grp` com grupos aleatórios.

**Métricas:** accuracy (principal), fidelidade, BA, macro-F1, nós, profundidade, consultas ao oráculo, e taxa de consultas fora do domínio
(`b4_dominio_consultas`).

**Ordem:**

1. Aprovar o pré-registo v3.2.
2. Implementar P1–P3 e as flags, com testes de equivalência (flags desligadas ≡ `main`).
3. Medir com o B4.
4. Medir o tempo de 1 unidade por dataset.
5. Correr as 20 unidades.

**Custo estimado (a medir):** 20–30 CPU-h, sobretudo por causa da porta com K = 5 e dos braços adicionais.

## 5. Decisões pendentes

| # | Decisão |
|---|---|
| D-a | Fallback da porta = `O_soft` no espaço original (P1) e margem com K = 5 (P2)? |
| D-b | Elegibilidade `z(O, D) ≥ 2` (P3)? |
| D-c | B4 tem efeito nulo em DEV: medi-lo só em ontologias com domínios declarados (UTI e confirmatórios), mantendo as ontologias DEV intactas? |
| D-d | Amostragem de fronteira também do lado do Original (`O_soft+bnd`), como exige o §2b? |
| D-e | Fixar η₀ = 1,0 e n₀ = S_min no pré-registo v3.2, como hipótese para os confirmatórios? |
