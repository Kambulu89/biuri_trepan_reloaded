"""Manifest v2, Fase 3f (preparação) — verificação das ontologias dos 6 datasets reais e dos seus controlos: HermiT (consistência), guarda de contaminação e
cobertura do matching ontologia×features do dataset. Usa o código de produção (``load_ontology_isolated``, ``run_owl_reasoner``, ``OntologyQualityGate``).
Uso: python ontology_verification.py OUT.json"""
import hashlib, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "validation", "benchmark")]
warnings.filterwarnings("ignore")
import ontology_controls as C

V2 = C.V2
CONTROLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ontologies", "controls")


def feature_names(ds):
    if ds == "synthetic_latent":
        import validation.benchmark.datasets_synthetic_latent as syn
        X, _, names, _, _ = syn.generate(4001)
        return list(names), len(X)
    import validation.benchmark.datasets as dsm
    for mod in ("datasets_categorical", "datasets_adult"):
        try:
            __import__(f"validation.benchmark.{mod}")
        except Exception:
            pass
    spec = dsm.REGISTRY[ds]
    out = spec.loader()
    return list(out[2]), len(out[0])


def verify(path, names):
    from core.owl_runtime import load_ontology_isolated
    from core.ontology_reasoner import run_owl_reasoner
    from core.ontology_quality import OntologyQualityGate
    C.assert_not_contaminated(path)
    t = time.time()
    onto = load_ontology_isolated(path)
    rep = run_owl_reasoner(onto, engine="hermit", infer_property_values=False)
    gate = OntologyQualityGate()
    decisions = gate.match_features(list(names), onto)
    accepted = [d for d in decisions if d.accepted]
    return {"sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "hermit_executed": bool(rep.get("executed")), "hermit_consistent": rep.get("consistent"),
            "hermit_error": rep.get("error"), "unsatisfiable_classes": rep.get("unsatisfiable_classes"), "matched_features": len(accepted), "n_features": len(names),
            "match_coverage": len(accepted) / max(1, len(names)), "seconds": round(time.time() - t, 1)}


if __name__ == "__main__":
    out = {}
    for ds in C.DATASETS:
        try:
            names, n_rows = feature_names(ds)
        except Exception as e:
            out[ds] = {"error": f"dataset loader: {e!r}"}
            continue
        out[ds] = {"n_rows": n_rows, "n_features": len(names)}
        for kind, path in (("correct", os.path.join(V2, f"{ds}.owl")), ("permuted", os.path.join(CONTROLS, f"{ds}_permuted.owl")), ("random", os.path.join(CONTROLS, f"{ds}_random.owl"))):
            try:
                out[ds][kind] = verify(path, names)
            except Exception as e:
                out[ds][kind] = {"error": repr(e)}
        print(ds, {k: (v.get("hermit_consistent"), round(v.get("match_coverage", 0), 2)) for k, v in out[ds].items() if isinstance(v, dict) and "sha256" in v}, flush=True)
    out["catalog_limitation"] = {"file": "data/ontology_catalog_v8.json", "confirmatory_ready": False,
                                 "reason": "nenhuma ontologia com governação externa, versionada e licenciada passou o quality gate; todas as ontologias usadas são curadas pelo projeto (independent=False)"}
    out["forbidden"] = {"adult_legacy_ontology": "data/adult_census_full_ontology.owl", "status": "CONTAMINATED_ONTOLOGY", "sha256": sorted(C.CONTAMINATED_SHA256)}
    json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
