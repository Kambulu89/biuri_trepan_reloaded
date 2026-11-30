# RELOADED_MANIFEST v2 — versão FECHADA (aprovada pelo utilizador; contém os ajustes da revisão final)

Estado: aprovado. O PR #29 (seletor v1) é **substituído** por este fluxo; transferiram-se apenas os componentes válidos e testados (λ, contrato EQ λ=0, `oracle_factory` + salvaguarda de contaminação, correção cosmética de `trepan_original.py`). Manifest legível por máquina: `validation/benchmark/RELOADED_MANIFEST_v2.json`.

Convenções: **[medido]** = número desta sessão (âmbito indicado); **[derivado]** = cálculo com modelo simples; **[protótipo]** = calculado fora do repositório em unidades de desenho, não é evidência confirmatória.
As **cinco decisões** do utilizador estão incorporadas (D1–D5, §13). Os invariantes (EQ, teste nunca usado, baselines congelados, C4.5 fora das decisões, só mecanismos ontológicos diferenciam o Reloaded) mantêm-se como no rascunho (§0).

---------------------------------------------------------------------------------------------------------------------------------
## 0. Invariantes
1. **EQ:** `λ ≡ 0 ⇒ Reloaded ≡ Original` exato (regras, previsões, consultas, fluxo ao oráculo), testado por fase.
2. **Teste nunca usado** na seleção, hiperparâmetros, ontologia, sementes ou datasets. DEV já observado (sementes 42/7/123/2024/11, UTI sintético, sementes 1–30 do protótipo, BC) é **exploratório para sempre**; a evidência confirmatória usa unidades novas pré-registadas (§10).
3. **Baselines congelados por hash** (Original canónico sobre o MLP original, C4.5, MLP, FrozenOracle); o que é novo entra como **braço novo**.
4. **C4.5 só em avaliação externa**, nunca em seleção/rejeição/tuning.
5. O «≥» é **objetivo de seleção**, não garantia no teste; espelhados e negativos reportam-se com igual destaque.

---------------------------------------------------------------------------------------------------------------------------------
## 1. Nível 1 e Nível 2 (decisão do utilizador, sem alterações)
**Nível 1 — extratores puros:** `O_T` (Original equivalente, λ≡0) e `R` (λ>0) destilam o **mesmo professor T** (MLP original ou híbrido aceite), com **o mesmo orçamento total de consultas, incluindo tuning, seleção e aninhamento**. Fidelidade em **duas colunas**: face a T e face ao MLP congelado (`oracle_id`). Braços: `O_MLP` (histórico congelado, referência), `O_T`, `O_T,tuned` (mesmo nº de ajustes λ=0 que o Reloaded), `R(λ,schedule)`, `C45` (externo).
**Nível 2 — professor híbrido:** `T_MLP`, `T_H`, **`T_E` (ensemble de 3 MLPs sem ontologia, mesma grelha de pesos e critério)**, `T_H,perm`, `T_H,rand`, todos destilados pelo mesmo Original canónico. Ganho atribuído à ontologia só se `T_H` superar **conjuntamente** (accuracy real e fidelidade ao MLP congelado, IC pareado > 0) `T_E`, `T_H,perm` e `T_H,rand`.

---------------------------------------------------------------------------------------------------------------------------------
## 2. Consumo de consultas medido (pedido 1) — **[medido: 2 sementes do UTI sintético, pipeline real da GUI, ontologia correta]**
Linhas consultadas ao oráculo (cada linha de cada chamada `predict`/`predict_proba` conta, incluindo repetições; não é «pontos únicos»):
| Estágio | Semente 42 | Semente 7 | Observação |
|---|---|---|---|
| Tuning **estrutural** (GUI; ontologia-cego; 3 partições; ≤ 6 candidatos de capacidade) | 2 248 797 | 1 752 021 | **comum a O e R** |
| Tuning **semântico** (extrator; 3 partições; ≤ 6 candidatos semânticos) | 1 550 272 | 387 549 | só o Reloaded; variação ×4 entre sementes |
| Ajuste final Original | 38 082 | 9 418 | |
| Ajuste final Reloaded | 158 952 | 42 346 | |
| **Total do pipeline** | **3 996 103** | **2 191 334** | |
O **seletor novo do PR #29** consumiu ≈ 346 000 linhas (9 ajustes, partição única) — ≈ 9 % do estágio semântico na semente 42 e ≈ 90 % na 7; **é pequeno face ao tuning existente**, e o empilhamento que importa é: estágio semântico atual (18 ajustes) **mais** o seletor. Limites: 2 sementes, um dataset sintético.

**Regra de orçamento (substitui o teto numérico fixo, que seria arbitrário com estes dados):**
- O estágio **semântico atual de `tune_scientific_trepan` é removido** e substituído pelo estágio Λ (§4–5); o estágio estrutural mantém-se igual e comum.
- Estágio Λ com **K = 3** e 9 candidatos (8 + Original): `N_fits = 9·3 + 1 = 28`.
- **Referência-alvo (revisão aprovada):** `28 · q_O`, com `q_O` = consultas do **ajuste final do Original da própria unidade** (sementes medidas: 9–38 mil ⇒ 0,26–1,07 M). **Limite absoluto de segurança** `B_max = 2,0 M linhas/unidade` (> máximo observado do estágio semântico, 1,55 M). Se excedido, redução determinística K = 3 → 2 → 1 e registo. O `28 · q_O` é **alvo, não teto rígido**: um ajuste final do Reloaded consumiu 4,2–4,5× mais linhas que o do Original (159 mil vs 38 mil; 42 mil vs 9,4 mil), logo, sem cache, 24 ajustes de Reloaded excedem `28 · q_O`.
- **Verificação obrigatória nas Fases 3a/3b:** (i) **por que razão** o Reloaded consome ≈ 4,2× mais consultas por ajuste (decompor por origem: orçamento de amostragem, EFSR/projeção, grupos, calibração); (ii) **taxa de acertos** da cache (`B2-C` + cache exata por fold).
- **Igualdade do braço `O_T,tuned` (Nível 1, revisão aprovada):** o orçamento de `O_T,tuned` é igualado ao de `R` em **linhas totais consultadas** (não em número de ajustes): os ajustes λ=0 (variantes de semente do fluxo de consultas, sem alterar a configuração científica) repetem-se até esgotar o orçamento de linhas consumido pelo Reloaded (seletor + ajustes), sem o exceder; registam-se ambos os totais e a diferença.
- **B2-C** (amostra-base e ordem de expansão do Original partilhadas por candidato e Original) + **cache exata partilhada dentro de cada *fold*** (resposta reutilizada para linhas idênticas; chave = bytes da linha + `oracle_id`). **A taxa de acertos da cache é a medir** na Fase 3b antes de se contar com poupança; o teto acima não a assume.
- Contabilidade `oracle_accounting_` por braço e por fase (estrutural, Λ, final).

---------------------------------------------------------------------------------------------------------------------------------
## 3. Candidatos Λ (sem alterações ao rascunho)
8 + Original: `const` λ₀ ∈ {0,25; 0,5; 1,0} × {histórica, `bounded`} (6); `decay` λ(n) = λ₀·γ^d (λ₀=1, γ=0,7); `coverage` λ(n) = λ₀·c(n) (fração das features candidatas do nó mapeadas na ontologia). λ₀ = 0 ⇒ Original exato nas 3 famílias. Hipótese a falsificar: `decay` melhora coerência/complexidade sem perder accuracy face a `const`.

---------------------------------------------------------------------------------------------------------------------------------
## 4. Porta de seleção e margens (D2)
- Comparação **só contra λ=0** (mesmo professor, linhas e sementes emparelhadas); limite inferior bootstrap emparelhado unilateral (α = 0,10; confirmação α = 0,05).
- **Critério primário** δ = 0 (reivindicações principais). **Secundário** δ = 0,01 (não-inferioridade). **δ = 0,05 proibido.**
- **Reportam-se sempre os dois critérios, separados**, com: % de casos com ganho estritamente positivo, **% de casos espelhados** (λ=0), % `NO_ADMISSIBLE_SOLUTION`, % `INSUFFICIENT_EVIDENCE`, e o ganho mínimo certificável da unidade.
- **Cross-fit K = 3 (D1):** cada candidato avaliado nas linhas de seleção de 3 partições com oráculo aninhado por partição (mesmos hiperparâmetros do final); diferenças emparelhadas agrupadas.
- **Escolha:** Pareto (accuracy↑, fidelidade↑, símbolos↓, coerência↑) entre elegíveis → maximin da margem → menos símbolos → λ₀ menor.

---------------------------------------------------------------------------------------------------------------------------------
## 5. Regimes de potência (D3) — o seletor **não** se desliga
| Regime | Condição | Comportamento | O que se pode afirmar |
|---|---|---|---|
| `FULL_GATE` | dev ≥ 400 | gate bootstrap por dataset (`LCB ≥ −δ`), K=3; se dev ≥ 600, confirmação independente (20 %, α = 0,05) | certificação por dataset dentro do ganho mínimo certificável |
| `LOW_POWER` | dev < 400 | o seletor **corre e escolhe** (δ=0, α=0,10), sem confirmação independente; resultado marcado `LOW_POWER` | **nenhuma certificação bootstrap por dataset**; a validação estatística faz-se **agregada entre datasets/sementes** (§10) |
- **Ganho mínimo certificável [derivado]:** `Δ_min ≈ z_{1−α}·√(q/n)` com q ≈ 0,15 (discordância medida) e α = 0,10: n = 63 ⇒ ≈ 6,3 pp; n = 190 (K=3 sobre 210) ⇒ ≈ 3,6 pp; n = 400 ⇒ ≈ 2,5 pp; n = 1000 ⇒ ≈ 1,6 pp. Reportado por unidade.
- O UTI sintético (dev = 210) fica em `LOW_POWER`; Iris/Wine/Heart idem se dev < 400. **Conclusões científicas** exigem **≥ 6 datasets reais com ontologia verificada** (D3); abaixo disso o resultado é rotulado «exploratório».

---------------------------------------------------------------------------------------------------------------------------------
## 6. Amostrador conjunto como fator comum (D4) e variância estrutural
**Desenho fatorial** aplicado **igualmente** a `O_T` (λ=0) e `R` (λ>0): `sampler ∈ {marginal (histórico, congelado), joint (novo)}`. O efeito de interesse, `R − O`, estima-se **dentro de cada nível**. O relatório final inclui também o **Original histórico/marginal** como referência adicional.
**Amostrador `joint` (especificação):** para um nó com restrições de caminho `C`, tomar as linhas reais de treino que satisfazem `C` (reservatório), escolher uma linha-base e perturbá-la com *jitter* gaussiano por feature (largura de banda de Silverman), recortando para as restrições de caminho e, quando houver ontologia, para `VALUE_BOUND`; se a região tiver < `n_min` linhas reais, recua para o amostrador marginal com rejeição e **regista a taxa de recuo**. Mesmo orçamento, mesma contabilidade e mesma cache. Não usa a ontologia (é igual para O e R); a variante ontológica por grupos fica como fator separado.
**Meta de variância:** desvio de Δ(R−O) com teste grande ≤ **1,0 pp** (medido hoje: 1,97 pp = 1,2 dados + 1,6 consultas **[medido, mundo sintético fechado]**), medido pelo mesmo protocolo de decomposição (30 problemas × 5 sementes de árvore, teste de 4000 linhas).
Outros fatores, também iguais para O e R: largura do beam {1, 2, 4}; seleção com m = 3 sementes de consultas (só dentro do seletor).

---------------------------------------------------------------------------------------------------------------------------------
## 7. Métrica de coerência semântica — definição matemática (pedido 2)
Dados: ontologia `O` que atribui a cada feature `i` um grupo `g(i) ∈ 𝒢 ∪ {∅}`; linhas de desenvolvimento `D` (só `X`, **sem rótulos e sem teste**).
1. **Dependência empírica:** `ρ_ij` = correlação de Spearman entre as features `i, j` em `D`.
2. **Coesão de grupo:** `G(g) = média_{i<j: g(i)=g(j)=g} |ρ_ij|` se `|g| ≥ 2`, senão 0.
3. **Índice de alinhamento ontologia×dados:** `A(O,D) = Σ_g w_g·G(g) / Σ_g w_g`, `w_g = C(|g|,2)`; `z(O,D) = (A − μ_perm)/σ_perm`, com `μ_perm, σ_perm` obtidos de 200 permutações dos rótulos de grupo que preservam os tamanhos. (Propriedade da ontologia nos dados: serve também como **diagnóstico de qualidade da ontologia**.)
4. **Coerência de uma divisão `s`:**
   - m-of-n com literais `l_1..l_k` (`k ≥ 2`), features `F`, direções `d_a = +1` (se `x > t`) ou `−1` (se `x ≤ t`): `c(s) = max(0, média_{a<b} σ_ab·|ρ_{f_a f_b}|)` se todas as features estão no mesmo grupo (senão 0), onde `σ_ab = +1` se `d_a·d_b·sinal(ρ) > 0` (polaridade consistente com a dependência) e `−1` caso contrário.
   - divisão de uma só feature `f`: `c(s) = G(g(f))` se `g(f) ≠ ∅`, senão 0.
5. **Coerência da árvore:** `SC(T,O,D) = média_{s ∈ nós internos} c(s)` ∈ [0, 1].
**Uso no Pareto:** `SC` do candidato face à ontologia em uso. **Salvaguarda:** se `z(O,D) < 2` (ontologia não alinhada com os dados), o objetivo de coerência é desligado e a unidade marcada `ONTOLOGY_NOT_ALIGNED`.

**Como discrimina a correta da permutada — [protótipo, 30 unidades sintéticas fora do repositório, ≠ unidades confirmatórias]:** unidade = 300 linhas com 9 features, 2 grupos verdadeiros (Gravidade: 4 escalas que medem a mesma gravidade latente; Renal: 3 medidas independentes do alvo); ontologia correta vs permutada (rótulos de grupo baralhados, mesmos tamanhos) vs partição aleatória; Reloaded (λ=1) em cada; oráculo logístico nas 210 linhas de dev; árvores pequenas (≈ 3,7 nós internos).
| | SC médio | A médio | z médio | z ≥ 3 / \|z\| < 2 |
|---|---|---|---|---|
| correta | 0,313 | 0,402 | +3,9 | 30/30 |
| permutada | 0,170 | 0,215 | +0,2 | 27/30 têm \|z\| < 2 |
| aleatória | 0,117 | 0,154 | −0,1 | 29/30 têm \|z\| < 2 |
`ΔSC(correta − permutada) = +0,143`, IC90 bootstrap [+0,106; +0,182], positivo em 25/30 unidades (2 empates). `ΔSC(correta − aleatória) = +0,196`, [+0,157; +0,237], 29/30.
**Critério pré-registado de validade da métrica (aplicado em ≥ 20 unidades novas, sementes `3001–3030`, aprovadas e reservadas para esta validação):** (a) limite inferior IC90 de `ΔSC(correta−permutada)` > 0; (b) `z` da ontologia correta ≥ 3 em ≥ 90 % das unidades e `|z| < 2` da permutada/aleatória em ≥ 80 %; senão a métrica sai do Pareto e fica só como reporte.
**Limite que o protótipo revelou (e que fica registado):** o **Original sem ontologia**, avaliado face à ontologia correta, teve SC = **0,333** (≥ 0,313 do Reloaded): neste mundo o sinal está nas features correlacionadas, logo qualquer boa árvore já é «coerente». **`SC` discrimina ontologias; não prova que o Reloaded melhora a coerência.** Para esta pergunta reporta-se `ΔSC(R − O_T)` face à mesma ontologia (aqui ≈ −0,02, sem ganho) e a hipótese «o Reloaded aumenta a coerência» só se considera apoiada se esse delta tiver limite inferior > 0 e superar os controlos (permutada/aleatória).

---------------------------------------------------------------------------------------------------------------------------------
## 8. Verificação de polaridade, complexidade (sem alterações)
Agregação de irmãos sob o pai só se: ≥ 80 % do peso `|e_i|` com o mesmo sinal e `min|e_i| ≥ ε`; sinal estável em ≥ 90 % de 200 *bootstraps* do nó; `IG(agregado) ≥ max IG(f_i) − τ`. Complexidade: nós internos, símbolos e `U(n,b)` (α=0,5; k=5). Teste de contrato: irmãos sintéticos de efeitos opostos nunca se fundem.

---------------------------------------------------------------------------------------------------------------------------------
## 9. Avaliação externa do candidato escolhido (pedido 2) — procedimento exato
Por unidade (dataset × repetição × dobra externa `f` de uma CV externa 5×3 repetida; uma só vez por dobra):
1. **Particionar:** `dev_f` (4/5) e `test_f` (1/5), estratificado; guardar `hash(test_f)`; **assert** `test_f ∩ dev_f = ∅`.
2. **Treinar o oráculo final** (MLP e, se aceite, professor híbrido) **só em `dev_f`**, com os hiperparâmetros escolhidos dentro de `dev_f` (estágio estrutural comum incluído). Congelar (`oracle_id`).
3. **Seletor (§4) só com `dev_f`:** cross-fit K = 3, oráculos aninhados, candidatos Λ, estado e escolha (`λ₀`, calibração, schedule). `test_f` não existe neste passo.
4. **Refazer o ajuste** do candidato escolhido (ou do Original equivalente, se espelhado/`INSUFFICIENT`) em **todo o `dev_f`** com o oráculo final e o orçamento do §2; refazer `O_T`, `O_T,tuned`, e o C4.5 (rótulos reais, só features ARFF) em `dev_f`.
5. **Prever `test_f`** com cada modelo no espaço correto (Reloaded no espaço enriquecido com o transformador ajustado em `dev_f`; Original/C4.5 no espaço original). O oráculo do teste = **MLP congelado** (`oracle_id`) para a fidelidade «ao MLP» e o professor T para a fidelidade «ao professor».
6. **`evaluate_external`:** Acc e Fid de `O_T`, Reloaded escolhido e C4.5, as 4 condições «≥» com limites bootstrap emparelhados (instâncias agrupadas por repetição), estado (`SELECTED_SEMANTIC`/`MIRRORED`/…), `strict`.
7. **Agregar:** por dataset (média sobre dobras/repetições) e **entre datasets** por *cluster bootstrap* por dataset (§10). Registar `test_used_for_selection = false` e o `hash(test_f)` no relatório.
Isto fecha a tabela das 5 sementes que ficou em falta (Fase 3a): para cada semente, o candidato escolhido é avaliado no teste conforme os passos 4–6; as sementes espelhadas reportam o Original.

---------------------------------------------------------------------------------------------------------------------------------
## 10. Inferência e dimensão da evidência
- **Unidade de inferência = dataset.** Conclusões científicas: **≥ 6 datasets reais com ontologia verificada** (D3); `LOW_POWER` valida-se **agregado** (cluster bootstrap por dataset sobre as diferenças `R − O_T`; pontos: média da diferença, IC, % estritamente positivos, % espelhados).
- Hoje há **um** dataset real com ontologia (Breast Cancer), mais o UTI sintético e sintéticos de forma fechada ⇒ qualquer resultado atual é rotulado «exploratório».
- **Proibido:** escolher datasets/sementes/ontologias depois de ver resultados; repetir unidades até obter a ordem; usar o teste na seleção.
- **Controlos obrigatórios:** ontologia permutada, grupos aleatórios (mesmos tamanhos), engenharia convencional (agregados guiados por dados, mesmo nº e tamanho de grupos), e `T_E` (Nível 2).

---------------------------------------------------------------------------------------------------------------------------------
## 11. Fases (cada uma com o seu teste de contrato verde antes da seguinte)
| Fase | Conteúdo | Teste de contrato / medição |
|---|---|---|
| 3a | `O_T`, `O_T,tuned`, procedimento §9 (fecha a tabela das 5 sementes) | EQ por braço; mesmo `oracle_id` e orçamento |
| 3b | Estágio Λ único (remove o estágio semântico atual), K=3, B2-C, cache por fold | orçamento medido ≤ teto §2; **taxa de acertos da cache medida**; seletor sem C4.5; contaminação recusada |
| 3c | λ(d) e λ por cobertura | λ₀=0 ≡ Original |
| 3d | Fatorial de amostrador (`marginal`/`joint`) e beam, iguais para O e R | Original canónico inalterado (hash); meta ≤ 1,0 pp |
| 3e | Métrica de coerência + diagnóstico `z` + polaridade | critério de validade §7 em ≥ 20 unidades novas |
| 3f | Estudo confirmatório em unidades novas (sementes `4001–4030`, bloco distinto de 3001–3030), com controlos | pré-registo congelado por hash |

---------------------------------------------------------------------------------------------------------------------------------
## 12. Limitações
Medição de consultas em 2 sementes de um dataset sintético (variação ×4 no estágio semântico); contagem em linhas consultadas (não em pontos únicos); potência e variância derivadas de modelos simples e de um mundo sintético fechado; protótipo de `SC` com árvores pequenas e oráculo logístico; um só dataset real com ontologia; o oráculo aninhado difere do final; `SC` mede alinhamento/uso de uma ontologia, não causalidade.

## 13. Registo de decisões
| # | Decisão do utilizador | Onde |
|---|---|---|
| D1 | K = 3 cross-fit + B2-C + cache por fold; medir o estágio atual antes do teto | §2, §4 |
| D2 | δ = 0 primário, 0,01 secundário (reportados separados com taxa de espelhados), 0,05 proibido | §4 |
| D3 | ≥ 6 datasets reais; seletor **não** se desliga: `FULL_GATE` (dev ≥ 400) e `LOW_POWER` (dev < 400, agregado entre datasets) | §5, §10 |
| D4 | Amostrador conjunto como fator comum igual para O e R; Original histórico como referência | §6 |
| D5 | PR #29 aberto e sem fundir até ao manifest v2 aprovado | — |
**Decisões finais (revisão do utilizador):**
1. `B_max = 2,0 M` aprovado como limite absoluto; `28·q_O` = referência-alvo; verificar a razão do consumo ≈ 4,2× e medir a cache (3a/3b); `O_T,tuned` igualado em **linhas totais** (§2).
2. Sementes `3001–3030` aprovadas **exclusivamente** para validar `SC` (Fase 3e). Bloco **distinto e reservado** para o estudo confirmatório (Fase 3f): **`4001–4030`**, pré-registado; nunca partilhado com 3001–3030, nem com sementes DEV já observadas.
3. Estágio estrutural comum **fora** do orçamento diferencial `O_T` vs `R` (idêntico e cego à ontologia); as suas consultas ficam sempre registadas em `oracle_accounting_`.
4. PR #29 **substituído** pelo fluxo do Manifest v2 (o seletor v1 não se funde na `main`).


## 14. Registo de implementação da Fase 3b (ver `docs/RELOADED_V2_FASE3B_RESULTADOS.md`)
* Cache exata por dobra com otimização `predict` ← `predict_proba` condicionada ao contrato `predict == classes_[argmax(predict_proba)]` (sonda contada; fallback separado).
* Estágio Λ único (K=3 cross-fit, oráculo aninhado, 6 candidatos + Original), substitui o estágio semântico antigo por omissão.
* Regra de K **medida** (substitui a razão assumida do rascunho): `K' = max k ≤ K : k · custo_físico(1.ª dobra) ≤ B_max`.
* `O_T,tuned` com cross-fit nas mesmas dobras e orçamento igual em **linhas físicas** totais.
* **Por decidir:** B2-C (`statistical_fallback`) não foi ativado (partilha por cache exata); fábrica de oráculo aninhado não cobre o professor híbrido ponderado.

## 15. Registo de implementação das Fases 3c e 3d
* **3c:** `semantic_lambda_schedule` (`depth_decay`, `coverage`), 8 candidatos + Original no estágio Λ; resultados em `docs/RELOADED_V2_FASE3C_RESULTADOS.md`.
* **3d:** `sampler ∈ {marginal, joint}` e `beam_width ∈ {1,2,4}` como factores comuns; o nível canónico é `(marginal, beam=2)` (o Original do BIURI usa `beam_width=2` por omissão). Resultados em `docs/RELOADED_V2_FASE3D_RESULTADOS.md`: o amostrador conjunto **não** reduziu a variância estrutural; a meta «SD total ≤ 1,0 pp» é inatingível por amostragem porque ≈ 1,0 pp é heterogeneidade real do efeito — proposta de redefinição: SD dentro do problema do Δ médio de m=3 sementes ≤ 1,0 pp.
* **Decisão de utilizador mantida:** B2-C continua desligado por omissão; só como factor exploratório isolado.
