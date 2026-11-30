# PRÉ-REGISTO CONGELÁVEL — Fase 3f (estudo confirmatório do Reloaded evoluído) — **RASCUNHO PARA APROVAÇÃO**

Estado: **rascunho, não congelado.** Congela-se (commit + SHA-256 de todos os ficheiros abaixo) só depois da tua aprovação; nenhuma unidade do estudo foi executada. Código no momento da redação: `10afa52cf0d8d7c6cf964f5efc27c186da710506`. As decisões pendentes estão no fim (§12) e **bloqueiam o congelamento**.

## 1. Objetivo e hipóteses (só afirmáveis com evidência; nada é imposto)
Contrato do projeto (CLAUDE.md §2): `Acc(R+OWL) > Acc(Original) > Acc(C4.5)` e `Fid(R+OWL) > Fid(Original)`, `Fid(R+OWL) > Fid(C4.5)`, nas mesmas instâncias e contra o mesmo MLP congelado. Dois níveis, sempre separados:
* **Nível 1** — `R` (Reloaded escolhido pelo estágio Λ, ou o Original equivalente se espelhado) vs `O_T` (Original equivalente, λ=0) e vs `O_T,tuned` (mesmo orçamento em linhas físicas), **mesmo professor T = MLP original congelado**. Critérios primários: acurácia e fidelidade (ao MLP congelado) **conjuntamente** `≥` (não-inferioridade, `δ=0`) e, separadamente, `>` (limite inferior bootstrap estritamente positivo). Secundário: `δ=0,01` (reportado em separado). `δ=0,05` proibido.
* **Nível 2** — professor híbrido `T_H` (+ controlos) destilado pelo MLP-Original canónico: `T_H` só se atribui à ontologia se superar **conjuntamente** (acurácia real e fidelidade ao MLP congelado, IC pareado > 0) `T_E` (ensemble de 3 MLPs sem ontologia), `T_H,perm` e `T_H,rand`.
* O C4.5 só entra no relato externo, nunca na seleção. Percentagens sempre sobre TODAS as unidades; nenhuma unidade/semente/dataset é excluída; `Original ≤ C4.5` numa unidade ⇒ `HIERARCHY_INFEASIBLE` (reporta-se, não se corrige).

## 2. Unidades, sementes e inferência
* **Sementes: 4001–4030** (bloco reservado; disjunto de DEV 42/7/123/2024/11 e de 3001–3030). Cada semente define a partição externa estratificada 80/20 do dataset, a semente do MLP e as sementes das árvores (`random_state = semente + j`, `j < m`).
* **Unidade de execução** = (dataset × semente); **unidade de inferência = dataset** (30 réplicas por dataset); agregação entre datasets por *cluster bootstrap* por dataset; leitura confirmatória só com **≥ 6 datasets**; abaixo disso, «exploratório».
* DEV já observado (UTI sintético, sementes 42/7/123/2024/11, 1–30 do protótipo, 3001–3030) é exploratório e **nunca** confirmatório.

## 3. Datasets e ontologias (verificadas nesta sessão)
| dataset | linhas × features | dev (80 %) | regime | ontologia (v2) sha256[:12] | HermiT correta/permutada/aleatória | cobertura de matching | sementes dos controlos (perm/aleat) |
|---|---|---|---|---|---|---|---|
| iris | 150 × 4 | 120 | LOW_POWER | `3c470d9d91d1` | ✔/✔/✔ | 100% | 4001/4002 |
| wine | 178 × 13 | 142 | LOW_POWER | `e6486bae442d` | ✔/✔/✔ | 100% | 4101/4102 |
| breast_cancer | 569 × 30 | 455 | FULL_GATE | `a6a8bd6c2bbf` | ✔/✔/✔ | 100% | 4201/4202 |
| digits | 1797 × 64 | 1438 | FULL_GATE | `6142046aff2e` | ✔/✔/✔ | 100% | 4301/4302 |
| german_credit | 1000 × 61 | 800 | FULL_GATE | `0cdee13b8d26` | ✔/✔/✔ | 100% | 4401/4402 |
| adult | 2000 × 103 | 1600 | FULL_GATE | `a317c8026064` | ✔/✔/✔ | 100% | 4501/4502 |

* Execução HermiT (Owlready2 + Java, `core/ontology_reasoner.run_owl_reasoner`) em 18 ficheiros: **todos consistentes, `executed=True`**; matching 100 % das features; guarda de contaminação ativa (por nome, SHA-256 e conteúdo): **a ontologia legada do Adult (`data/adult_census_full_ontology.owl`, `CONTAMINATED_ONTOLOGY`) é recusada**; só `v2/adult.owl` é usada.
* **Limitação registada (obrigatória):** `data/ontology_catalog_v8.json` declara `confirmatory_ready = false` — *«nenhuma ontologia com governação externa, versionada e licenciada passou o quality gate do projeto»*; todas as ontologias acima são **curadas pelo próprio projeto** (`independent = False`). Qualquer conclusão é condicionada a esta limitação.
* Regimes de potência (divisão 80/20): `FULL_GATE` (dev ≥ 400) em breast_cancer, digits, german_credit, adult; `LOW_POWER` (dev < 400) em iris e wine — o seletor corre e escolhe, mas sem certificação bootstrap por dataset; para esses datasets só vale a leitura agregada entre datasets/sementes.
* **Controlos de ontologia** (`validation/benchmark/ontology_controls.py`, sementes pré-registadas na tabela; ficheiros em `validation/benchmark/ontologies/controls/`): *permutada* (relabeling isomorfo do conteúdo semântico entre propriedades) e *aleatória* (domínios redistribuídos com os mesmos tamanhos de grupo + relações derivadas com a mesma operação e alvos aleatórios); invariantes testados (mesmo vocabulário, tamanhos de grupo, operações e nº de relações).

## 4. Braços por unidade
Nível 1: `O_MLP` (histórico congelado, referência), `O_T`, `O_T,tuned`, `R`, `C4.5` (externo). Nível 2: `T_MLP`, `T_H`, `T_E`, `T_H,perm`, `T_H,rand`. **Controlo de engenharia convencional de features: NÃO implementado** (ver §12-D).

## 5. Procedimento por unidade (Manifest v2 §9, implementado em `core/reloaded_v2_protocol.evaluate_unit`)
Partição externa → oráculo/professor treinado só no desenvolvimento → seletor Λ só com o desenvolvimento → refit do candidato escolhido (ou Original equivalente) + `O_T` + `O_T,tuned` (orçamento em **linhas físicas** iguais) + C4.5 → só então se prevê o teste (`hash(teste)` fixado antes; `test_used_for_selection=false`). Estágio Λ: **K=3** (cross-fit, oráculo aninhado por dobra), **m=5** sementes de consultas por ajuste, 8 candidatos + Original (λ₀∈{0,25;0,5;1}×{histórica,`bounded`}, `depth_decay` γ=0,7, `coverage`), cache exata por dobra, **`coherence_metric='sc'`** (`z<2` ⇒ `ONTOLOGY_NOT_ALIGNED`, objetivo de coerência desligado), amostrador `marginal` e `beam=2` (canónico; `joint` e `B2-C` desligados), `δ=0` primário.

## 6. Orçamento (medido; **decisão pendente §12-A**)
Medição real com m=5 e `sc` por omissão (UTI sintético, 4 das 5 sementes DEV; a 5.ª não terminou à data):
| semente | estado | escolhido | K (motivo) | linhas físicas Λ | lógicas Λ | acertos cache | alvo 28·q_O | Λ/alvo | R total (Λ+final) | O_T,tuned total (variantes) | R≥O_T acc,fid (diff pp) | R≥O_T,tuned acc,fid (diff pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | MIRRORED_ORIGINAL | original | 1 (k_reduced_3_to_1) | 1,085,621 | 3,397,991 | 68 % | 1,067,332 | 1.02 | 1,123,740 | 1,101,850 (27; excesso 0) | +0.0, +0.0 | +4.4, -4.4 |
| 7 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 249,593 | 1,042,586 | 76 % | 261,996 | 0.95 | 258,950 | 252,588 (23; excesso 0) | +0.0, +0.0 | +0.0, -4.4 |
| 123 | MIRRORED_ORIGINAL | original | 3 (k_requested) | 725,935 | 2,489,066 | 71 % | 246,624 | 2.94 | 734,743 | 727,738 (27; excesso 0) | +0.0, +0.0 | +6.7*, -6.7 |
| 2024 | MIRRORED_ORIGINAL | original | 1 (k_reduced_3_to_1) | 1,187,161 | 3,411,194 | 65 % | 1,070,132 | 1.11 | 1,225,380 | 1,184,485 (29; excesso 0) | +0.0, +0.0 | -3.3, -1.1 |
| 11 | sem resultado |
* O estágio Λ gastou 0,25–1,19 M linhas físicas (sempre ≤ `B_max` = 2,0 M), mas **excedeu a referência-alvo `28·q_O` em 3 de 4 unidades (até 2,94×)**; e em 2 de 4 a regra de K (custo medido da 1.ª dobra completa) **reduziu K de 3 para 1** (a 1.ª dobra com m=5 já custa ≈ 1,1 M): perde-se o cross-fit (70 linhas de seleção em vez de 210). Em datasets maiores (digits, adult) o custo de uma só dobra com m=5 ultrapassará 2,0 M: **`B_max` absoluto não escala**.
* Todas as 4 unidades terminaram `MIRRORED_ORIGINAL` (nenhuma seleção semântica); alinhamento `ONTOLOGY_ALIGNED` (`z ≥ 2`) em todas.

## 7. Estatística
Porta de proteção só contra `O_T` (bootstrap pareado unilateral, α=0,10, 1000 reamostragens); escolha por Pareto (acurácia↑, fidelidade↑, nós↓, `SC`↑) → maximin da margem → menos nós → λ menor. Relato: % de unidades com ganho estritamente positivo, % espelhadas, % sem solução admissível, % `INSUFFICIENT_EVIDENCE`/`LOW_POWER`; hierarquia por `core/hierarchy_contract.evaluate_joint` (estados `JOINT_HIERARCHY_SATISFIED|TRADEOFF|NOT_SATISFIED|HIERARCHY_INFEASIBLE|INSUFFICIENT_EVIDENCE`). Acurácia ≠ precisão; precisão macro, F1 macro, balanced accuracy e recall só complementam. Estados lógicos ≠ evidência (`OBSERVED_JOINT_GAIN|SUPPORTED_JOINT_GAIN`).

## 8. Nível 2 — implementação e benchmark de CPU
* `core/nested_hybrid_teacher.py`: `NestedHybridBuilder` reconstrói o professor híbrido **chamando o próprio `train_mlp_residual_onto` de produção** numa cópia profunda do sistema, só com as linhas de ajuste da dobra, com o espaço de features já selecionado herdado (`preselected_feature_space=True`); `build_ensemble_teacher` (`T_E`) com 3 MLPs sem ontologia (mesma arquitetura, 3 sementes), mesma grelha e gate; `nested_oracle_factory(view, teacher_arm)` despacha para eles.
* **Benchmark (1 reconstrução, 200 linhas, sintético, máquina com 4 processos concorrentes):** produção ≈ **426 s**; reconstrução aninhada ≈ **423 s** (sem pesquisa de hiperparâmetros: `optimize=False`; com os defaults de produção seria mais lento). **Equivalência exata ao professor de produção NÃO verificada**: no caso sintético os componentes empataram (BA = 1,0) e os pesos escolhidos diferiram (produção: residual; aninhado: ontológico), logo as previsões diferem; garante-se apenas determinismo e isolamento do estado.
* Limitações do Nível 2: (i) a seleção semântica supervisionada herdada usou as linhas de desenvolvimento completas (inclui as retidas de cada dobra); (ii) hiperparâmetros não são re-pesquisados por dobra (opção `search=True` disponível, muito mais lenta); (iii) `T_H,perm`/`T_H,rand` exigem a pipeline completa por ontologia de controlo (orquestração, sem código novo).

## 9. Estimativa de computação (**decisão pendente §12-B**)
Medido: GUI/MLP ≈ 7–8 min por unidade (UTI, 1 CPU, 4 concorrentes) + estágio Λ/unidade ≈ 15 min (m=5); Nível 2 acrescenta ≈ 3 reconstruções híbridas (≈ 7 min cada neste caso) por unidade e por braço híbrido. Extrapolando para 180 unidades (6 × 30): **≈ 90 CPU-horas só no Nível 1**, **≈ 300 CPU-horas** com o Nível 2 e os 2 controlos (≈ 25 h e ≈ 75 h em relógio com 4 CPUs), e datasets maiores (digits, adult) custarão mais que o UTI. Não cabe numa só sessão; proponho execução em blocos de sementes fixados de antemão (A: 4001–4010, B: 4011–4020, C: 4021–4030), ordem fixa, sem paragem condicionada a resultados.

## 10. Proibições (mantidas)
Teste nunca na seleção; datasets/sementes/ontologias não se mudam depois de ver resultados; sem repetir unidades até obter a ordem; baselines congelados (Original canónico, C4.5, MLP, FrozenOracle) intactos por hash (`test_joint_sampler.py`); `λ₀=0 ≡ Original` em todas as famílias (testes 1/3c/3d/3e); só mecanismos ontológicos distinguem o Reloaded.

## 11. Ficheiros congelados (SHA-256 no JSON `validation/benchmark/RELOADED_PREREGISTRATION_3F.json`)
Código do estágio/protocolo/seletor/SC/polaridade/cache/construtor aninhado/Original/Reloaded/extrator, manifest v2, verificação e manifesto dos controlos, catálogo de ontologias. O hash final será recalculado no momento do congelamento.

## 12. Decisões pendentes (bloqueiam o congelamento)
* **A. Orçamento com m=5:** `B_max=2,0 M` absoluto força K=1 em unidades médias e será ultrapassado em datasets grandes. Opções: (i) `B_max` por unidade = `c·q_O` (proponho c = 40, pré-registado; mantém 2,0 M como piso); (ii) m=3 nos datasets grandes; (iii) aceitar K=1. Medi 4 unidades; a 5.ª está em curso.
* **B. Computação:** aprovar blocos A/B/C e, para o Nível 2, o subconjunto de sementes/datasets (ex.: 4001–4010 nos 6 datasets) dado o custo.
* **C. Porta de polaridade no confirmatório:** ligada no `OntologyProcessor` (opt-in); está **desligada** no desenho base (nunca foi medido o seu efeito); proponho um braço exploratório `R+polaridade`, não primário.
* **D. Controlo de engenharia convencional de features** (exigido pelo manifest): não existe; implementar (agregados guiados por dados com os mesmos tamanhos de grupo) ou retirar do desenho e declarar a limitação.
* **E. Equivalência do `T_H` aninhado:** aceitar a limitação (determinismo + isolamento, sem igualdade exata) ou exigir um teste de equivalência numa pipeline com gate não degenerado.
* **F. Ontologias curadas pelo projeto** (`confirmatory_ready=false`): aceitar a declaração de limitação ou obter ontologias independentes antes de congelar.
