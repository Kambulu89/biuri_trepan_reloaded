"""Gera o RASCUNHO do manifest v2 (``docs/b1b4/manifest_v2/BENCHMARK_MANIFEST_v2.DRAFT.json``). NÃO é o manifest congelado.

Não escreve em ``validation/benchmark/`` (onde ``latest_manifest_path`` o trataria como congelado). Regista: hashes do código atual e deriva face ao v1, contrato de equivalência
(allowlist vazia), regras de seeds, datasets CONFIRM (por verificar), grelhas/margens, braços, plano estatístico, hashes dos documentos de protocolo e identificadores experimentais.
A geração é determinística (sem relógio no conteúdo com hash).  ``python -m validation.confirm.build_manifest_v2_draft``
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from validation.benchmark.manifest import FROZEN_CODE_FILES, manifest_digest
from validation.confirm.inspect_candidates import CANDIDATES, EC3

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "b1b4" / "manifest_v2" / "BENCHMARK_MANIFEST_v2.DRAFT.json"
PROTOCOL_DOCS = ("02_PROTOCOLO_EXPERIMENTAL.md", "04_MATRIZ_ABLACAO.md", "05_CONTRATO_SUPERIORIDADE.md", "07_CONTRATO_EQUIVALENCIA.md",
                 "08_ELEGIBILIDADE_DATASETS.md", "09_AUTORIA_ONTOLOGIAS_E_CONGELAMENTO_OWL.md", "10_GRELHAS_MARGENS_CUSTO.md", "11_PLANO_V1_FASE1A.md")
CONFIRM_SEED_RULE = "seed_i = int(sha256('BIURI-CONFIRM-v2/{i}'), 16) mod (2**31 - 1), i = 1..10"
DEV_SEEDS = [42, 7, 123, 2024, 11]


def confirm_seeds() -> list:
    return [int(hashlib.sha256(f"BIURI-CONFIRM-v2/{i}".encode()).hexdigest(), 16) % (2**31 - 1) for i in range(1, 11)]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _equivalence_reference() -> Dict[str, Any]:
    d = ROOT / "docs" / "b1b4" / "manifest_v2"
    files = {n: _sha(d / n) for n in ("equivalence_v1_to_current.md", "equivalence_v1_to_current.json", "equivalence_provenance.json",
                                      "equivalence_v1_to_current_UNPINNED_ENV.md") if (d / n).exists()}
    if not files:
        return {"status": "PENDING"}
    ref = {"status": "DEV_PARTIAL", "files_sha256": files, "units": "iris(42,7) wine(42,7) breast_cancer(42)",
           "scientific_fields": "PASS exato sob ambiente numérico fixado; 2 campos de contabilidade/instrumentação diferem por dataset",
           "not_covered": ["digits", "other seeds", "other machines"], "optimized_commit": "1789c17"}
    # A1 (docs/auditoria_missao_master/A1_DERIVA_MANIFEST_V1.md): relatório v1 -> bb2a3c6, que cobre os commits posteriores a 1789c17.
    a1 = d / "equivalencia_v1_bb2a3c6"
    a1_files = {p.name: _sha(p) for p in sorted(a1.glob("*")) if p.is_file()} if a1.is_dir() else {}
    if a1_files:
        ref["a1_v1_to_bb2a3c6"] = {
            "status": "DEV_PARTIAL", "optimized_commit": "bb2a3c6", "files_sha256": a1_files,
            "units": "iris(42,7) wine(42,7) breast_cancer(42)",
            "scientific_fields": "IGUAL exato em 30 pares unidade x braço e na configuração do tuning; 2 campos só existem no código atual (instrumentação)",
            "not_covered": ["digits", "other seeds", "other datasets", "other machines"]}
    return ref


def build() -> Dict[str, Any]:
    v1 = json.loads((ROOT / "validation/benchmark/BENCHMARK_MANIFEST_v1.json").read_text(encoding="utf-8"))
    cur = {f: _sha(ROOT / f) for f in FROZEN_CODE_FILES}
    drift = sorted(f for f, h in cur.items() if v1["frozen_code_sha256"].get(f) != h)
    m: Dict[str, Any] = {
        "manifest_version": "2-DRAFT", "frozen": False, "supersedes": "BENCHMARK_MANIFEST_v1.json",
        "status": "DRAFT_NOT_FROZEN: datasets por verificar, ontologias por escrever, hashes de código a re-congelar na entrada da Fase 1a",
        "experiment_family_id": "BIURI-B1B4-v2",
        "stage_ids": {"0": "BIURI-B1B4-v2/S0-dev-conformance", "1": "BIURI-B1B4-v2/S1-confirm-primary", "2": "BIURI-B1B4-v2/S2-confirm-attribution",
                      "3": "BIURI-B1B4-v2/S3-opaque-and-track-M", "4": "BIURI-B1B4-v2/S4-factorial"},
        "unit_id_scheme": "{experiment_family_id}/{stage}/{dataset_id}/{seed}/{arm_id}",
        "architecture": {"statement": "Reloaded = Original + extensão ontológica", "equivalence_contract": "E1-E9 (docs/b1b4/07_CONTRATO_EQUIVALENCIA.md)",
                         "equivalence_allowlist": [], "known_nonconformities": [{"id": "V1", "status": "fixed_verified", "fix_phase": "1a", "evidence": "docs/b1b4/13_RELATORIO_FASE1A.md"}, {"id": "V2", "status": "resolved_by_contract_v2.0_S0S3", "fix_phase": "1b", "evidence": "docs/b1b4/15_RELATORIO_FASE1B_V2.md (parte redundante corrigida) + docs/b1b4/07_CONTRATO_EQUIVALENCIA.md §9 (caso 4 = estado S3: porção Original ≡ Original isolado + tentativa auditada)"}]},
        "hierarchy": {"accuracy": "Accuracy_R_OWL > Accuracy_Original > Accuracy_C45", "fidelity": "Fidelity_R_OWL > Fidelity_Original",
                      "delta_accuracy": 0.0, "delta_fidelity": 0.0, "nu_fidelity_selection": 0.0, "comparison": "strict, unrounded",
                      "statuses": ["HIERARCHY_SATISFIED", "HIERARCHY_NOT_SATISFIED", "HIERARCHY_INFEASIBLE", "INSUFFICIENT_EVIDENCE"],
                      "evidence_levels": ["observed_only", "statistically_sustained"], "fidelity_loss_tolerance": "exploratory sensitivity only; never used to claim fidelity superiority",
                      "margins_status": "APPROVED D-8 (2026-12-13)",
                      "nu_sensitivity_offline": {"values": [0.0, 0.005, 0.01, 0.02], "requires": "SelectionRecord com as métricas OOF de todos os candidatos", "use": "sensibilidade reportada; nunca altera a seleção principal (nu=0)"}},
        "code_freeze": {"files": cur, "v1_hashes": v1["frozen_code_sha256"], "drift_vs_v1": drift,
                        "drift_policy": "Original/tuning mudaram desde o v1 (otimizações exatas de engenharia); re-congelar só com relatório de equivalência v1->atual versionado (ver Doc. 12 D-13)",
                        "equivalence_report_v1_to_current": _equivalence_reference()},
        "splits": {"scheme": "holdout", "test_size": 0.25, "stratified": True, "dev_seeds": DEV_SEEDS, "confirm_seeds_rule": CONFIRM_SEED_RULE, "confirm_seeds": confirm_seeds()},
        "eligibility_criteria": {"EC3": EC3, "documented_in": "docs/b1b4/08_ELEGIBILIDADE_DATASETS.md", "sha256": _sha(ROOT / "docs/b1b4/08_ELEGIBILIDADE_DATASETS.md")},
        "datasets_confirm_primary": [k for k, v in sorted(CANDIDATES.items(), key=lambda kv: kv[1]["order"]) if v["primary"]],
        "datasets_confirm_status": {"statlog_german_credit": "INELIGIBLE (EC1, exposto)", "occupancy_detection": "INELIGIBLE (EC4, série temporal)",
                                    "others": "PENDING verification (UCI inacessível no ambiente de desenvolvimento)"},
        "datasets_confirm_reserves_ordered": [k for k, v in sorted(CANDIDATES.items(), key=lambda kv: kv[1]["order"]) if not v["primary"]],
        "datasets_dev": ["iris", "wine", "breast_cancer", "digits", "synthetic_binary", "synthetic_3class"],
        "dataset_pins": {k: {"uci_id_expected": v["uci_id"], "data_sha256": "PENDING", "license": "PENDING", "ontology_freeze": "PENDING"} for k, v in CANDIDATES.items() if v["primary"]},
        "ontology_protocol": {"doc": "docs/b1b4/09_AUTORIA_ONTOLOGIAS_E_CONGELAMENTO_OWL.md", "sha256": _sha(ROOT / "docs/b1b4/09_AUTORIA_ONTOLOGIAS_E_CONGELAMENTO_OWL.md"),
                              "freeze_tag": "ontologies-confirm-v1", "hash": "sha256 of OWL bytes", "mutation_after_freeze": "forbidden"},
        "arms": {"A": "c45_canonical", "B": "trepan_original", "C": "reloaded_no_ontology_equivalence_control", "D": "reloaded_owl_real_variants_R0..R7",
                 "E": "reloaded_owl_permuted_or_random_controls", "F": "conventional_feature_engineering_controls",
                 "extra": ["original_on_owl_representation", "mlp_ontological_track_M"]},
        "grids": {"lambda_b1b": [0.0, 0.05, 0.10, 0.20, 0.40, 0.80], "lambda_b1b_definition": "score_i = s_i + clip(m_i, -lambda*s_i, +lambda*s_i); max statistical deviation per node = 2*lambda/(1+lambda) (Doc. 10 §1)",
                  "lambda_b1b_ceiling": "PENDING D-14: 0.80 (89 % de desvio máximo) só como extremo histórico ou teto prático 0.40",
                  "legacy_semantic_lambda": [0.0, 0.5, 1.0, 2.5], "inner_folds_K": 3, "b1_variants": ["A_tie_break", "B_bounded", "C_normalised"],
                  "grid_status": "APPROVED D-8 (2026-12-13): definição clip simétrica, variantes A/B/C, K=3; teto de lambda pendente da D-14"},
        "statistics": {"alpha": 0.05, "within_dataset": "Nadeau-Bengio corrected resampled t + paired bootstrap", "across_datasets": "one-sided Wilcoxon signed-rank + bootstrap CI over datasets",
                       "multiplicity": "Holm over {H1,H2,H3}", "equivalence": "TOST margin 0.01 (non-inferiority/no-effect only)", "H0": "exact equivalence R0=O"},
        "protocol_documents": {d: _sha(ROOT / "docs/b1b4" / d) for d in PROTOCOL_DOCS if (ROOT / "docs/b1b4" / d).exists()},
        "freeze_preconditions_status": {
            "datasets verified by inspection (EC1-EC8)": "PENDING: ficheiros a fornecer pelo responsável (UCI inacessível no ambiente de desenvolvimento)",
            "ontologies authored, validated and hashed": "PENDING",
            "V1 fixed + EQ tests green + golden anchor equal": "V1 fixed (Doc. 13); V2 resolvida pelo contrato EQ v2.0; tests/test_eq_reloaded_original.py 203 passed, 40 skipped em 0ad4b5a (Linux); a repetir no commit de congelamento",
            "baseline hash drift resolved (D-13)": "DEV_PARTIAL: equivalência exata v1 -> bb2a3c6 em 5 unidades (code_freeze.equivalence_report_v1_to_current.a1_v1_to_bb2a3c6); aceleração exata do tuning (PR #43, trepan_original a65c7106…) igual a bee2a76 com tolerância 0 nas mesmas 5 unidades, digits/42 e sintético 4 000 (A1_DERIVA_MANIFEST_V1.md §6)",
            "user approval of grids and margins (D-8)": "APPROVED 2026-12-13: clip simétrico (Doc. 10 §1), delta=0, nu=0 com sensibilidade offline [0, 0.02]; teto de lambda decidido com a D-14"},
        "freeze_preconditions": ["datasets verified by inspection (EC1-EC8)", "ontologies authored, validated and hashed", "V1 fixed + EQ tests green + golden anchor equal",
                                 "baseline hash drift resolved (D-13)", "user approval of grids and margins (D-8)"],
    }
    m["manifest_sha256"] = manifest_digest(m)
    return m


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    m = build()
    OUT.write_text(json.dumps(m, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(OUT, m["manifest_sha256"], "drift:", m["code_freeze"]["drift_vs_v1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
