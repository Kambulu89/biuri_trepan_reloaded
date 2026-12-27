"""Valida as 12 OWL da 4.4 (família S) sem treinar modelos: reasoner, quality gate, correspondência, grupos iguais aos da folha e contaminação.

    python docs/v4_nextgen/ontologias_v4_44/validar.py [--so <dataset> ...]        # escreve validacao/<dataset>.json
"""
import csv
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")


def validate(dataset):
    from core.ontology_quality import OntologyQualityGate
    from core.ontology_reasoner import run_owl_reasoner
    from core.owl_runtime import load_ontology_isolated
    from validation.benchmark.eval_v4_44 import load_owl, load_unit
    path = ROOT / "validation" / "benchmark" / "ontologies" / f"{dataset}.owl"
    meta = json.loads((ROOT / "data" / "confirm" / dataset / "dictionary.json").read_text(encoding="utf-8"))
    names = [f["name"] for f in meta["features"]]
    onto = load_ontology_isolated(str(path))
    reasoner = run_owl_reasoner(onto, engine="hermit", infer_property_values=True, debug=0)
    gate = OntologyQualityGate().evaluate(names, onto, reasoner_report=reasoner, require_reasoner=True)
    matches = {m["feature"]: str(m.get("entity_name")) for m in gate.matches if m.get("accepted")}
    sheet = {}
    for a in csv.DictReader((HERE / "atributos.csv").open(encoding="utf-8")):
        if a["dataset"] == dataset:
            sheet.setdefault(a["conceito"], []).append(a["atributo"])
    expected = {frozenset(v) for v in sheet.values() if len(v) >= 2}
    ds, origins, _ = load_unit(dataset)                    # o mesmo caminho da campanha: atributos → colunas codificadas
    owl = load_owl(dataset, ds, origins)
    groups = [sorted({origins[j]["source_column"] for j in g}) for g in owl.groups]
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    entities = {norm(e.name) for e in onto.classes()} | {norm(v) for e in list(onto.classes()) + list(onto.data_properties()) for v in e.label}
    target = {norm(v) for v in [meta["target"]["name"], *meta["target"]["classes"]]}
    checks = {
        "gate_aceite": bool(gate.accepted), "todos_os_atributos_reconhecidos": matches == {n: f"has_{n}" for n in names},
        "sem_individuos": not list(onto.individuals()), "grupos_iguais_aos_da_folha": {frozenset(g) for g in groups} == expected,
        "sem_nome_ou_valor_do_alvo": not (entities & target), "sem_intervalos_nem_limiares": not owl.constraints.axioms,
    }
    return {"dataset": dataset, "owl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "ok": all(checks.values()), "checks": checks, "issues": list(gate.issues),
            "attributes": len(names), "encoded_columns": len(ds.feature_names), "groups": groups, "columns_per_group": [len(g) for g in owl.groups]}


def main():
    ids = sys.argv[2:] if sys.argv[1:2] == ["--so"] else sorted({a["dataset"] for a in csv.DictReader((HERE / "atributos.csv").open(encoding="utf-8"))})
    (HERE / "validacao").mkdir(exist_ok=True)
    bad = 0
    for d in ids:
        r = validate(d)
        (HERE / "validacao" / f"{d}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(d, "OK" if r["ok"] else [k for k, v in r["checks"].items() if not v], r["attributes"], "atributos", r["encoded_columns"], "colunas", [len(g) for g in r["groups"]], flush=True)
        bad += not r["ok"]
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
