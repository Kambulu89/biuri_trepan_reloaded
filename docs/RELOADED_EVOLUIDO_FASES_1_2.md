# Reloaded evoluído — Fases 1 e 2 (parâmetro mestre λ + seletor com porta de proteção)

Manifest: `validation/benchmark/RELOADED_SELECTOR_MANIFEST_v1.json` (novo, versionado; **não** altera `BENCHMARK_MANIFEST_v1` nem os baselines congelados).
Código: `core/trepan_reloaded_historical.py` (λ), `core/reloaded_selector.py` (seletor). Testes: `tests/test_semantic_lambda.py`, `tests/test_reloaded_selector.py`.

## Objetivo (e o que NÃO é)
**Decisão interna** (dados de desenvolvimento): `Acc(R) ≥ Acc(Original)` e `Fid(R) ≥ Fid(Original)`, **só contra o Original equivalente (λ=0)**.
**Reporte externo** (teste independente, nunca decide): `Acc(R) ≥ Acc(C4.5)` e `Fid(R) ≥ Fid(C4.5)`. O C4.5 **não participa** na seleção/rejeição: um concorrente
dentro da regra de decisão faria do Reloaded um meta-seletor dependente do concorrente e rejeitaria melhorias legítimas da ontologia sempre que o MLP fosse
inferior ao C4.5. Nada disto é um resultado imposto nem uma garantia no teste (maldição do vencedor). «≥» (não-inferioridade) ≠ «>» (superioridade estrita): o seletor reporta
sempre em que condições o limite inferior é estritamente positivo. Um «espelho» do Original cumpre «≥» trivialmente, por isso é reportado como
`MIRRORED_ORIGINAL`, nunca como sucesso.

## Fase 1 — parâmetro mestre `semantic_lambda` (λ ∈ [0, 1])
* `λ = 1` (omissão): comportamento anterior **bit a bit** (multiplicar por 1.0 é exato; os testes *golden* de `test_eq_reloaded_original.py` continuam a passar).
* `λ = 0`: **≡ TREPAN Original**, mesmo com ontologia efetiva (E1–E9 exatos: regras, previsões, consultas, fluxo exato ao oráculo, auditorias). Estado EQ **S2**
  (entradas semânticas dadas, nenhum mecanismo executado) ou **S0** (nada dado).
* `0 < λ < 1`: escala os termos semânticos do score — `α`, `β`, expoente do peso semântico, coesão de grupo, oportunidade semântica do EFSR.
  A seleção de consultas do EFSR por erro (parte não semântica) não é escalada.
* `λ` é um hiperparâmetro explícito (a limitação D do texto «matemático» colado não se aplica ao BIURI).

## Fase 2 — seletor multiobjetivo com porta de proteção
1. **Candidatos**: Original (≡ λ=0, ponto seguro/fallback) + Reloaded com `λ ∈ {0.25, 0.5, 0.75, 1}` × calibração `{histórica, bounded}`; mesmo oráculo,
   dados de ajuste, semente e orçamento por árvore.
2. **Partição de seleção** interna (30 %, estratificada, disjunta do ajuste; o teste nunca é aberto). Métricas: acurácia real, fidelidade ao oráculo,
   nós, coerência semântica (**proxy**: taxa de uso da ontologia nos splits).
3. **Porta**: candidato semântico elegível ⇔ limite inferior (bootstrap emparelhado unilateral, `alpha = 0.10`) da diferença de acurácia e de fidelidade face ao
   **Original equivalente (λ=0)** ≥ `−δ` (`δ = 0` por omissão). Sem C4.5.
4. **Escolha**: frente de Pareto (acurácia↑ fidelidade↑ nós↓ coerência↑) entre elegíveis → maximin da margem → menos nós → λ menor.
5. **Estados**: `SELECTED_SEMANTIC`, `MIRRORED_ORIGINAL` (nenhum candidato com efeito próprio passou), `INSUFFICIENT_EVIDENCE` (< 30 linhas de seleção).
   Candidatos com previsões idênticas às do Original não contam como seleção semântica. A avaliação **externa** (`evaluate_external`) relata no teste as
   4 condições «≥» (diferença, limites bootstrap, `satisfied`, `strict`) e o estado espelhado; se o Original não supera o C4.5, a cadeia é inviável nesse dado
   (`HIERARCHY_INFEASIBLE`) e isso é o resultado, não um critério de rejeição.
6. **Contabilidade**: todas as consultas ao oráculo da seleção ficam em `selection_oracle_queries` (nunca ocultas).

```python
from core.reloaded_selector import SelectorConfig, select_reloaded_config
res = select_reloaded_config(X_dev, y_dev, oracle, feature_names=names, base_params={...}, reloaded_fit_kwargs={...}, config=SelectorConfig())
res.status, res.chosen_params      # {'semantic_lambda': ..., 'semantic_calibration': ...}; refazer o fit na totalidade do desenvolvimento
# depois, no teste independente (só reporte): evaluate_external(y_true=..., y_oracle=..., original_pred=..., reloaded_pred=..., c45_pred=..., selection=res)
```

## Evidência (o que foi executado)
* Testes: λ=0 ≡ Original (6 cenários efetivos × 3 sementes × 2 tipos de problema, fluxo ao oráculo incluído); λ=1 ≡ omissão; validação; 18 testes do seletor
  (inclui propriedade «o escolhido nunca viola a porta» e determinismo).
* **Simulação de proteção** (30 problemas sintéticos de forma fechada, 200 linhas de desenvolvimento, **teste de 400 linhas nunca visto pelo seletor**;
  porta **só contra o Original**, sem C4.5; conhecimento semântico artificial, **sem sinal ontológico real**, logo o comportamento correto seria espelhar):

| Política | Selecionados semânticos | Δ acurácia vs Original (média; pior) | Δ fidelidade (média; pior) | Degrada > 2 pp (acc / fid) |
|---|---|---|---|---|
| Sempre λ = 1 (sem seletor) | — | +0,46 pp; −4,7 | +0,34 pp; −7,3 | 4 / 6 de 30 |
| Seletor δ = 0 | 2 de 30 | −0,20 pp; −7,0 | −0,13 pp; −7,0 | 1 / 1 |
| Seletor δ = 0,02 | 5 de 30 | −0,16 pp; −7,0 | −0,14 pp; −7,0 | 1 / 1 |
| Seletor δ = 0,05 | 14 de 30 | −0,00 pp; −7,0 | −0,10 pp; −7,0 | 1 / 2 |

Leitura: com o C4.5 fora da porta o seletor aceita mais candidatos (2, 5 e 14 de 30), mas continua a escolher alguns que **degradam no teste** (um caso de −7 pp em todas as
margens): é a **maldição do vencedor** — com 60 linhas de seleção o limite inferior é ruidoso. A política «sempre λ = 1» degrada mais vezes (4/6 de 30), por isso a porta reduz,
mas **não elimina**, a degradação. Estes números não mostram ganho do Reloaded (o gerador não tem sinal ontológico) e **não** substituem o estudo com sinal real/sintético e controlos.
(Uma versão anterior desta tabela, calculada com o C4.5 dentro da porta, foi descartada: dava 0–1 selecionados porque o concorrente bloqueava candidatos legítimos.)

### Independência do oráculo (achado ao integrar no pipeline real)
Ao correr o seletor sobre o pipeline real (MLP treinado em todo o desenvolvimento), acurácia e fidelidade foram **idênticas em todos os candidatos**: o MLP viu as linhas de
seleção, logo coincide com os rótulos reais nelas e a seleção não é independente (limites inflacionados). Correções: (i) `oracle_factory(X_fit, y_fit)` treina um oráculo
**aninhado só na partição de ajuste** (mesmos hiperparâmetros) que ajusta os candidatos e rotula a seleção; (ii) salvaguarda `max_oracle_label_agreement = 0,97`: sem oráculo aninhado
e com acordo oráculo×rótulos acima disso, o estado é `INSUFFICIENT_EVIDENCE` (devolve o Original equivalente). O resultado reporta `oracle_label_agreement_selection` e `oracle_nested`.

## Diagnósticos pedidos antes de qualquer merge
**1. Variância ±5,0 nas 5 sementes.** Decomposição num mundo sintético de forma fechada (30 problemas × 5 sementes de árvore, teste de 4000 linhas; mesmo orçamento pequeno de testes):
SD de Δ(Reloaded−Original) = **1,97 pp** (1,2 entre conjuntos de dados + 1,6 só pela aleatoriedade das consultas; o Original sozinho varia 1,0 pp), discordância média
Original×Reloaded q = 0,151. Com um teste de **90 linhas** (as 5 sementes UTI) o ruído binomial do teste soma √(q/90) = **4,1 pp**: SD esperado ≈ 4,55 pp ≈ o ±5,0 observado.
Ou seja, ~80 % da variância é amostragem do teste (n = 90), ~20 % é variação estrutural (dados + consultas). Limites: mundo sintético e orçamento pequeno, sem o MLP real.
**2. Professor híbrido.** `WeightedHybridOracle` = combinação convexa de probabilidades (soft) de 3 modelos treinados nos rótulos reais do desenvolvimento (MLP original, MLP
ontológico em features enriquecidas, MLP residual sobre [prob. base + features ontológicas]); pesos por grelha (passo 0,1) na validação interna, aceite só se o ganho de utilidade
≥ 0,002 e massa ontológica > 0. Em produção o Reloaded destila este professor, o Original destila o MLP original: **o oráculo difere**, logo o «Original equivalente»
do Nível 1 (mesmo oráculo) não se verifica; a fidelidade é medida face ao MLP original.
**3. Independência da seleção:** ver secção acima; com oráculo aninhado, nas 5 sementes UTI a ontologia correta teve 2/5 sementes com seleção semântica (3/40 candidatos elegíveis) e a
permutada 0/5 (0/40). Amostra mínima; não é evidência de ganho.

## Limitações e próximos passos
* Seleção por partição única de 30 %: potência baixa. Próximo passo natural: **seleção por validação cruzada (cross-fit)**, que triplica as linhas de seleção
  ao custo de K× mais ajustes (e consultas, contabilizadas).
* Coerência semântica ainda é um proxy; falta métrica validada contra o controlo permutado.
* Não integrado na GUI (Fase 3): o seletor é uma API de `core`.
* Fases por fazer: redução de complexidade guiada por ontologia (agregados pai, poda), consultas ao oráculo restritas ao domínio, estudo com réplicas e controlos
  (ontologia permutada, grupos aleatórios, engenharia convencional) e unidade de inferência = dataset.
* Qualquer afirmação de ganho exige esse estudo; DEV já observado nunca é confirmatório.

## Registo de desvios do TREPAN Original do BIURI face ao artigo (Craven & Shavlik 1995) — **não corrigidos** (baseline congelado)
Documentados aqui para a tese; corrigi-los altera o Original e exige decisão explícita e novo manifest.

| Elemento | Artigo | BIURI (`core/trepan_original.py`) |
|---|---|---|
| Critério de divisão | gain ratio (como C4.5) | Information Gain (`gain_ratio` só opcional) |
| Paragem (ε = δ = 0,05) | intervalo de confiança sobre `p_c`; `P(p_c < 1−ε) < δ` | limite inferior de Wilson com `z = 1,96` se δ ≤ 0,05 senão 1,645 (**`z` não varia com δ**; o preset `thesis_1996` com δ = 0,01 corre como 0,05) |
| m-of-n | hill-climbing, operadores `m-of-n+1` e `m+1-of-n+1` | `beam_width = 2`; operadores não auditados |
| Limites | 15 nós internos | `max_nodes = 31` (equivalente), + `max_depth = 8`, `min_samples_leaf = 4`, `max_features_per_node = 12`, `max_queries = 10000` (engenharia) |

E do **Reloaded** face ao artigo (ECAI 2020 / AIJ 2021): o BIURI não implementa `IC(Xᵢ)` nem `IG′ = (1−IC)·IG`; usa
`score = ganho·peso^k + α·OntoDepth + β·ErrorCoverage` (aditivo; a profundidade favorece conceitos mais específicos, o oposto do IC do artigo),
mais EFSR, projeção de consultas e portas (gates) próprias. Os artigos demonstram compreensibilidade humana, não superioridade em acurácia/fidelidade
(tabela 3: o Reloaded tem ligeiramente menos de ambas).
