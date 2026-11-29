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
