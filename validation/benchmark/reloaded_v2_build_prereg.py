"""Gera o pré-registo da Fase 3f (docs/RELOADED_V2_PREREGISTO_3F.md + RELOADED_PREREGISTRATION_3F.json) com os SHA-256 dos ficheiros congelados.
Uso: python reloaded_v2_build_prereg.py [--freeze]   (--freeze marca o estado como FROZEN; sem a flag fica DRAFT)"""
import hashlib, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, "validation/benchmark")
import ontology_controls as C

FROZEN_FILES = [
    "core/reloaded_lambda_stage.py", "core/reloaded_v2_protocol.py", "core/reloaded_selector.py", "core/semantic_coherence.py", "core/semantic_polarity.py",
    "core/oracle_cache.py", "core/nested_hybrid_teacher.py", "core/trepan_original.py", "core/trepan_reloaded_historical.py", "core/trepan_reloaded_extractor.py",
    "core/trepan.py", "core/ontology_processor.py", "core/hierarchy_contract.py", "core/hybrid_oracle.py",
    "validation/benchmark/RELOADED_MANIFEST_v2.json", "validation/benchmark/ontology_controls.py", "validation/benchmark/ontology_verification.py",
    "validation/benchmark/ontologies/controls/VERIFICATION.json", "validation/benchmark/ontologies/controls/CONTROLS_MANIFEST.json",
    "validation/benchmark/reloaded_v2_confirmatory_runner.py", "validation/benchmark/reloaded_v2_wave_queue.py", "validation/benchmark/reloaded_v2_phase3a_driver.py",
    "validation/benchmark/datasets_synthetic_latent.py", "validation/benchmark/reloaded_v2_sc_validation.py", "data/ontology_catalog_v8.json",
] + [f"validation/benchmark/ontologies/v2/{d}.owl" for d in C.DATASETS] + \
    [f"validation/benchmark/ontologies/controls/{d}_{k}.owl" for d in C.DATASETS for k in ("permuted", "random")]


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def main(freeze):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hashes = {f: sha(f) for f in FROZEN_FILES}
    V = json.load(open("validation/benchmark/ontologies/controls/VERIFICATION.json"))
    dev = lambda n: int(round(0.7 * n))                                # a GUI parte 70/30 estratificado
    rows = ["| dataset | linhas × features | dev (70 %) | regime | ontologia v2 sha256[:12] | HermiT correta/perm./aleat. | matching | sementes dos controlos (perm/aleat) |", "|---|---|---|---|---|---|---|---|"]
    for ds in C.DATASETS:
        x = V[ds]; n = x["n_rows"]; d = dev(n); h = lambda k: "✔" if x[k].get("hermit_consistent") else "✘"
        rows.append(f"| {ds} | {n} × {x['n_features']} | {d} | {'FULL_GATE' if d >= 400 else 'LOW_POWER'} | `{x['correct']['sha256'][:12]}` | {h('correct')}/{h('permuted')}/{h('random')} | {x['correct']['match_coverage']:.0%} | {C.control_seed(ds, 'permuted')}/{C.control_seed(ds, 'random')} |")
    status = "CONGELADO" if freeze else "RASCUNHO (não congelado)"
    doc = f"""# PRÉ-REGISTO v2.1 — Fase 3f (estudo confirmatório do Reloaded evoluído) — **{status}**

> **Emenda de exequibilidade computacional (v2.1)** à v2.0 (congelada em `47e494f1`). A Vaga 1 da v2.0 foi **interrompida sem que qualquer resultado fosse lido** (apenas se confirmou, pelo nome dos ficheiros, que nenhuma unidade tinha terminado; o diretório foi renomeado `wave1_ABORTED_UNREAD_v2.0` e nunca será aberto para análise). Alterações: (1) estágio estrutural/MLP da GUI partilhado por (dataset, semente) por cache exata e GUI em modo *lean*; (2) `m=3` no estágio Λ (K=3, `B_max=max(2,0 M, 80·q_O)`); (3) matriz reduzida: synthetic_latent 4001–4010 e 6 reais × 4001–4005, Nível 2/polaridade em {{breast_cancer, german_credit, adult}} e synthetic_latent (4001–4005); **digits em formato reduzido** (sementes 4001–4003, `m=1`, só Nível 1) por inexequibilidade medida no piloto; (4) pilotos de calibração na semente 9001 (fora do bloco).

Código no momento da redação: `{head}` (o commit que inclui este ficheiro é o do congelamento). SHA-256 dos {len(hashes)} ficheiros congelados em `validation/benchmark/RELOADED_PREREGISTRATION_3F.json`; qualquer alteração posterior a esses ficheiros invalida o pré-registo (exige novo manifest versionado). Nenhuma unidade confirmatória foi executada antes do congelamento (os pilotos usaram a semente 9001, fora do bloco).

## 1. Hipóteses (só afirmáveis com evidência; nada é imposto)
Contrato do projeto: `Acc(R+OWL) > Acc(Original) > Acc(C4.5)`; `Fid(R+OWL) > Fid(Original)` e `> Fid(C4.5)`, mesmas instâncias, mesmo MLP congelado. **Nível 1** — `R` vs `O_T` (e vs `O_T,tuned`, mesmo orçamento em linhas físicas), professor `T = MLP`; critério primário `δ=0` (acurácia e fidelidade conjuntamente ≥; e, separadamente, limite inferior > 0), secundário `δ=0,01`, `δ=0,05` proibido. **Nível 2** — `T_H` só se atribui à ontologia se superar conjuntamente `T_E`, `T_H,perm`, `T_H,rand` e `T_H,conv` (IC pareado > 0 em acurácia real e em fidelidade ao MLP congelado). C4.5 só no relato externo. Percentagens sobre TODAS as unidades; nenhuma unidade excluída; `Original ≤ C4.5` ⇒ `HIERARCHY_INFEASIBLE` (reporta-se).

## 2. Unidades e inferência
Sementes **4001–4030** (bloco reservado; a v2.1 usa só 4001–4010 no sintético, 4001–4005 nos reais e 4001–4003 no digits; disjunto de DEV 42/7/123/2024/11 e de 3001–3030); unidade de execução = dataset × semente × braço; unidade de inferência = dataset; agregação por *cluster bootstrap* por dataset; conclusões só com **≥ 6 datasets reais** (o digits conta como dataset com n=3 sementes, limitação declarada), senão «exploratório». Nos datasets reais a semente baralha as linhas (a GUI faz depois a partição estratificada 70/30 com `random_state=42`) e fixa as sementes das árvores (`+j`); no sintético a semente gera dados novos.

## 3. Datasets, ontologias e controlos
{chr(10).join(rows)}

* **Correção ao rascunho:** a GUI parte 70/30 (não 80/20): `breast_cancer` tem dev = 398 < 400 ⇒ **`LOW_POWER`** (o rascunho dizia FULL_GATE). `FULL_GATE`: digits, german_credit, adult. O sintético (dev = 210), iris e wine são `LOW_POWER`.
* HermiT (Owlready2 + Java, `run_owl_reasoner`): **21 ficheiros consistentes** (7 ontologias × correta/permutada/aleatória), matching 100 %. Guarda de contaminação (nome, SHA-256, conteúdo): a ontologia legada do Adult é recusada; só `v2/adult.owl`.
* **Controlos de ontologia:** *permutada* (relabeling isomorfo) e *aleatória* (domínios e relações aleatórios com os mesmos tamanhos/operações) pré-gerados; ***engenharia convencional*** (`ontology_controls.conventional_ontology`): mesmo nº e tamanhos de grupos formados **só** por |ρ de Spearman| em X do desenvolvimento da unidade (agrupamento guloso por tamanho, determinístico), **sem relações derivadas** e sem OWL/rótulos/teste, passando pela mesma pipeline de agregados/seleção.
* **Limitação (obrigatória):** `data/ontology_catalog_v8.json` declara `confirmatory_ready = false`; todas as ontologias são curadas pelo projeto (`independent = False`). Garantias verificadas: nenhuma usa informação de `test_f` (a convencional só vê X de desenvolvimento; as demais são estáticas), todas passam HermiT, todas são confrontadas com os 3 controlos negativos.

## 4. Braços por unidade (por dataset × semente)
Nível 1 (professor MLP): `correta`, `permutada`, `aleatória`, `convencional` (4 execuções da pipeline). Nível 2: `T_H` com ontologia correta/permutada/aleatória/convencional e `T_E` (5 execuções). Braço **exploratório** `correta + polaridade ligada` (1 execução; nunca primário). Em cada execução: `O_MLP` (referência), `O_T`, `O_T,tuned`, `R`, `C4.5`.

## 5. Procedimento por execução (Manifest v2 §9; `core/reloaded_v2_protocol.evaluate_unit`)
Partição → professor treinado só no desenvolvimento → estágio Λ só com o desenvolvimento → refit de `R` (ou Original equivalente), `O_T`, `O_T,tuned` (mesmas linhas físicas) e C4.5 → só então se prevê o teste (`hash(teste)` fixado antes; `test_used_for_selection=false`). Estágio Λ: **K=3** cross-fit com oráculo aninhado por dobra (Nível 2: `NestedHybridBuilder`/`T_E`), **m=3 sementes de consulta** (v2.1; `m=1` só no formato reduzido do digits, parâmetro global do estágio fixado na orquestração), 8 candidatos + Original, cache exata por dobra, `coherence_metric='sc'` (`z<2` ⇒ `ONTOLOGY_NOT_ALIGNED`), `sampler=marginal`, `beam=2`, **B2-C e `joint` desligados**, porta de polaridade **desligada** (exceto no braço exploratório), `δ=0` primário.

## 6. Orçamento (decisão A fechada)
`B_max(unidade) = max(2,0 M, 80·q_O)` linhas físicas (`q_O` = ajuste final do Original da unidade); **K = 3 fixo**; se o custo medido da 1.ª dobra não couber, reduz-se **primeiro m (5→3→1)** e só depois K; `O_T,tuned` e `R` com orçamento idêntico em linhas físicas totais. Previsão (não medida): nas unidades onde, com m=5, a 1.ª dobra custa 1,1–1,2 M e `80·q_O ≈ 3,05 M`, a regra escolhe m=3 mantendo K=3. Medição anterior (4 unidades DEV, m=5, B_max=2,0 M): K caiu para 1 em 2 delas — razão da alteração.

## 7. Estatística
Porta só contra `O_T` (bootstrap pareado unilateral α=0,10, 1000 reamostragens); Pareto (acurácia↑, fidelidade↑, nós↓, `SC`↑) → maximin da margem → menos nós → λ menor. Relato: % de unidades com ganho estrito, % espelhadas, % sem solução, % `INSUFFICIENT_EVIDENCE`/`LOW_POWER`; hierarquia por `core/hierarchy_contract.evaluate_joint`; acurácia ≠ precisão (precisão macro, F1 macro, balanced accuracy, recall só complementam); estado lógico ≠ evidência (`OBSERVED_JOINT_GAIN|SUPPORTED_JOINT_GAIN`).

## 8. Nível 2 — implementação e verificação (decisão E fechada)
`NestedHybridBuilder` chama o próprio `train_mlp_residual_onto` de produção numa cópia profunda do sistema, só com as linhas de ajuste da dobra, com o espaço de features herdado; `T_E` = 3 MLPs sem ontologia, mesma grelha/gate. **Teste de equivalência sem empate** (`tests/test_nested_hybrid_teacher.py`): dados com ruído, pesos híbridos {{original 0,1; ontológico 0,5; residual 0,4}} (não degenerados), BA de validação < 1: probabilidades **exatamente iguais** (`np.array_equal`) entre produção e construtor com o mesmo MLP original; determinismo exato de ambos. Limitações: a seleção semântica supervisionada herdada usa as linhas de desenvolvimento completas; hiperparâmetros não são re-pesquisados por dobra (`search=False`); o teste usa um preset de CV mais curto igual nos dois lados.

## 9. Plano de execução (v2.1) e computação
* **Matriz v2.1 (272 execuções da pipeline):** Vaga 1 = sementes 4001–4005 × {{synthetic_latent, breast_cancer, german_credit}} (150); Vaga 2 = 4001–4005 × {{adult, iris, wine}} + **digits em formato reduzido** (sementes 4001–4003, `m=1`, só Nível 1 com as 4 variantes de ontologia; 12) (102); Vaga 3 = synthetic_latent 4006–4010, só Nível 1 (20). Nível 2 (T_H ×4 variantes + T_E) e braço exploratório da polaridade só em {{breast_cancer, german_credit, adult}} e synthetic_latent (4001–4005). O digits não tem Nível 2 nem polaridade (**limitação declarada**: n=3 unidades de inferência-semente; conclusões do digits só descritivas). Ordem fixa, retomável, sem paragem condicionada a resultados; nenhuma vaga serve para afinar hiperparâmetros nem para *optional stopping*.
* **Partilha do estágio estrutural** (cego à ontologia, cache exata por (dataset, semente)) e GUI em modo *lean* (o estágio Λ corre só no protocolo, não duplicado na GUI): reduz o custo por execução sem alterar nenhum resultado científico (equivalência exata das saídas partilhadas).
* **Pilotos de calibração (semente 9001, fora do bloco; só tempos, linhas, K efetivo e aceitação do professor):** breast_cancer MLP/H/E: K=3, m=3, 496 mil linhas físicas, cache 79 %, execução do protocolo ≈ 21 min (estágio estrutural 7,9 min); T_H e T_E **rejeitados** pelas portas (Nível 2 degenerado ≡ MLP, relatado como tal). german_credit T_H: K=3, m=3, 1,54 M linhas, cache 69 %, protocolo ≈ 42 min (estrutural 11,4 min), T_H rejeitado. adult T_H: K=3, m=3, 1,26 M linhas, cache 74 %, protocolo ≈ 31 min, T_H **aceite** (professor híbrido construído por dobra). digits (m=3): estágio estrutural 78 min; estágio Λ **> 90 min sem concluir** — interrompido pela regra de exequibilidade ⇒ formato reduzido (m=1, 3 sementes, Nível 1).
* **Persistência:** `unit_*.json` concluídos, `queue_wave*.jsonl` e caches estruturais partilhadas são versionados em `results/confirmatory_3f/` em lotes pequenos durante a execução (commits periódicos).
* **Histórico:** a Vaga 1 da v2.0 foi interrompida sem leitura de resultados (`wave1_ABORTED_UNREAD_v2.0`, nunca aberto).

## 10. Proibições (mantidas)
Teste nunca na seleção; datasets/sementes/ontologias não mudam depois de ver resultados; sem repetir unidades até obter a ordem; baselines congelados por hash; `λ₀ = 0 ≡ Original` em todas as famílias; só mecanismos ontológicos distinguem o Reloaded.

## 11. Decisões fechadas
A (orçamento), B (vagas), C (polaridade só como braço exploratório), D (controlo convencional implementado e testado), E (equivalência exata verificada), F (limitação das ontologias declarada) — conforme instruções do utilizador.
"""
    open("docs/RELOADED_V2_1_PREREGISTO_3F.md", "w", encoding="utf-8").write(doc)
    js = {"preregistration": "RELOADED_PREREGISTRATION_3F_v2_1", "status": "FROZEN" if freeze else "DRAFT_NOT_FROZEN", "code_commit_at_writing": head, "seeds": "4001-4010 (synthetic_latent), 4001-4005 (real), digits 4001-4003",
          "pilot_seed": 9001, "datasets": list(C.DATASETS), "dev_fraction": 0.7,
          "arms": {"level1_teacher_MLP": ["correct", "permuted", "random", "conventional"], "level2": ["T_H correct/permuted/random/conventional", "T_E"], "exploratory": ["correct+polarity"]},
          "stage": {"K": 3, "m_seeds": 3, "m_large": 3, "large_dev_rows": 1000, "b_max_rows_floor": 2000000, "b_max_c": 80, "coherence_metric": "sc", "delta_primary": 0.0, "delta_secondary": 0.01,
                    "sampler": "marginal", "beam_width": 2, "b2c": False, "polarity_gate_primary": False},
          "waves": {"1": "4001-4005 x synthetic_latent,breast_cancer,german_credit (150 pipeline runs)", "2": "4001-4005 x adult,iris,wine + digits 4001-4003 reduced (m=1, Level 1 only) (102 runs)", "3": "synthetic_latent 4006-4010, Level 1 only (20 runs)"}, "total_pipeline_runs": 272,
          "digits_reduced": {"seeds": "4001-4003", "m_seeds": 1, "arms": "Level 1 x 4 variants", "reason": "pilot 9001: structural stage 78 min + Lambda stage >90 min at m=3 (not finished); closed in reduced format so the dataset is kept"},
          "file_sha256": hashes}
    json.dump(js, open("validation/benchmark/RELOADED_PREREGISTRATION_3F_v2_1.json", "w"), ensure_ascii=False, indent=1)
    print(js["status"], len(hashes), "ficheiros")


if __name__ == "__main__":
    main("--freeze" in sys.argv)
