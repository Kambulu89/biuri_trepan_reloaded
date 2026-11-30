"""Manifest v2, Fase 3f (preparação) — controlos NEGATIVOS de ontologia: PERMUTADA e ALEATÓRIA, e guarda contra a ontologia contaminada.

Ambos preservam o vocabulário (mesmas propriedades/colunas, mesmos rótulos, mesmos intervalos) e os tamanhos dos grupos; só destroem o CONHECIMENTO:
  * ``permuted``: relabeling isomorfo — o conteúdo semântico de cada propriedade (classe-domínio + relações derivadas declaradas) passa para outra propriedade
    segundo uma permutação π, com os alvos das relações renomeados de forma consistente (a estrutura da ontologia fica intacta, o mapeamento para as colunas fica trocado);
  * ``random``: os domínios são redistribuídos aleatoriamente (mesmos tamanhos de grupo) E as relações derivadas mantêm o nº e a operação mas com alvos aleatórios.
Dependem só do texto OWL (agnóstico ao dataset); determinísticos dada a semente. Escolha das sementes pré-registada (4001–4030 + offset do dataset), nunca após ver resultados.
Uso: python ontology_controls.py OUT_DIR   (gera os controlos dos 6 datasets reais a partir das ontologias v2)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np

PROP_BLOCK = re.compile(r'<owl:DatatypeProperty rdf:about="#([^"]+)">(.*?)</owl:DatatypeProperty>', re.S)
DOMAIN = re.compile(r'\s*<rdfs:domain rdf:resource="#([^"]+)"/>')
REL = re.compile(r'<derivedRelation rdf:datatype="[^"]*">([^<]*)</derivedRelation>(?:\s*<knowledgeStatus[^>]*>[^<]*</knowledgeStatus>)?(?:\s*<rdfs:comment[^>]*>[^<]*</rdfs:comment>)?', re.S)
CONTAMINATED_SHA256 = {"8b204e73c6b0a616434b1cf6a933e9e2a042ee48e97627a74e7c673965392049"}      # data/adult_census_full_ontology.owl (CONTAMINATED_ONTOLOGY)
FORBIDDEN_NAMES = ("adult_census_full_ontology",)


class ContaminatedOntologyError(ValueError):
    pass


def assert_not_contaminated(path: str) -> None:
    """Recusa a ontologia legada do Adult (contém linhas do dataset e o alvo) por nome e por SHA-256."""
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if sha in CONTAMINATED_SHA256 or any(n in os.path.basename(path).lower() for n in FORBIDDEN_NAMES):
        raise ContaminatedOntologyError(f"ontologia contaminada recusada: {path}")
    text = open(path, encoding="utf-8").read()
    if re.search(r"rowIndex|HighIncomeAdult|LowIncomeAdult", text):
        raise ContaminatedOntologyError(f"ontologia com instâncias/alvo do dataset recusada: {path}")


def _blocks(text: str) -> Tuple[List[str], Dict[str, dict]]:
    names, info = [], {}
    for m in PROP_BLOCK.finditer(text):
        name, body = m.group(1), m.group(2)
        dom = DOMAIN.search(body)
        rels = [r.group(1) for r in REL.finditer(body)]
        names.append(name)
        info[name] = {"domain": dom.group(1) if dom else None, "relations": rels, "span": m.span(), "body": body}
    return names, info


def _target(rel: str) -> Tuple[str, str, str]:
    """'op:hasX[:a:b]' -> (op, alvo, sufixo de expoentes)."""
    parts = rel.split(":")
    return parts[0], parts[1], (":" + ":".join(parts[2:])) if len(parts) > 2 else ""


def _rebuild(body: str, domain: str, relations: List[str], status: str) -> str:
    body = DOMAIN.sub(f'\n  <rdfs:domain rdf:resource="#{domain}"/>', body, count=1) if DOMAIN.search(body) else body
    body = REL.sub("", body)
    xs = "http://www.w3.org/2001/XMLSchema#string"
    add = "".join(f'  <derivedRelation rdf:datatype="{xs}">{r}</derivedRelation>\n'
                  f'  <knowledgeStatus rdf:datatype="{xs}">{r} — {status}</knowledgeStatus>\n'
                  f'  <rdfs:comment rdf:datatype="{xs}">{r} ({status}): relação gerada por controlo negativo; sem significado de domínio.</rdfs:comment>\n' for r in relations)
    return body.rstrip() + "\n" + add


def _apply(text: str, per_prop: Dict[str, Tuple[str, List[str]]], status: str) -> str:
    _, info = _blocks(text)
    out, last = [], 0
    for name, meta in info.items():
        a, b = meta["span"]
        domain, rels = per_prop[name]
        out.append(text[last:a])
        out.append(f'<owl:DatatypeProperty rdf:about="#{name}">{_rebuild(meta["body"], domain, rels, status)}</owl:DatatypeProperty>')
        last = b
    out.append(text[last:])
    return "".join(out)


def permuted_ontology(text: str, seed: int) -> str:
    names, info = _blocks(text)
    rng = np.random.default_rng(int(seed))
    pi = list(rng.permutation(len(names)))
    while len(names) > 1 and pi == list(range(len(names))):          # nunca a identidade
        pi = list(rng.permutation(len(names)))
    idx = {n: i for i, n in enumerate(names)}
    inv = {int(pi[i]): i for i in range(len(names))}
    per = {}
    for i, name in enumerate(names):
        src = info[names[pi[i]]]                                      # a propriedade i recebe o conteúdo da propriedade π(i)
        rels = []
        for r in src["relations"]:
            op, tgt, suf = _target(r)
            t = tgt[1:] if tgt.startswith("#") else tgt
            if t in idx:
                rels.append(f"{op}:{names[inv[idx[t]]]}{suf}")        # alvo t -> a propriedade que passou a carregar o conteúdo de t
        per[name] = (src["domain"] or info[name]["domain"], rels)
    return _apply(text, per, "PERMUTADO (controlo negativo)")


def random_ontology(text: str, seed: int) -> str:
    names, info = _blocks(text)
    rng = np.random.default_rng(int(seed))
    domains = [info[n]["domain"] for n in names]
    shuffled = list(domains)
    rng.shuffle(shuffled)                                             # mesmos tamanhos de grupo
    per = {}
    for n, dom in zip(names, shuffled):
        rels = []
        for r in info[n]["relations"]:
            op, _, suf = _target(r)
            others = [o for o in names if o != n]
            rels.append(f"{op}:{others[int(rng.integers(0, len(others)))]}{suf}")   # mesma operação, alvo aleatório
        per[n] = (dom or info[n]["domain"], rels)
    return _apply(text, per, "ALEATORIO (controlo negativo)")


def structure_summary(text: str) -> dict:
    names, info = _blocks(text)
    from collections import Counter
    return {"properties": sorted(names), "domain_sizes": sorted(Counter(i["domain"] for i in info.values()).values()),
            "relation_ops": sorted(_target(r)[0] for i in info.values() for r in i["relations"]), "n_relations": sum(len(i["relations"]) for i in info.values())}


DATASETS = {"iris": 0, "wine": 1, "breast_cancer": 2, "digits": 3, "german_credit": 4, "adult": 5}
V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ontologies", "v2")


def control_seed(dataset: str, kind: str, base: int = 4001) -> int:
    """Semente pré-registada: base (4001) + 100·índice do dataset + (0 permutada | 1 aleatória)."""
    return base + 100 * DATASETS[dataset] + (0 if kind == "permuted" else 1)


def generate_all(out_dir: str) -> Dict[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    for ds in DATASETS:
        src = os.path.join(V2, f"{ds}.owl")
        assert_not_contaminated(src)
        text = open(src, encoding="utf-8").read()
        for kind, fn in (("permuted", permuted_ontology), ("random", random_ontology)):
            dest = os.path.join(out_dir, f"{ds}_{kind}.owl")
            ctl = fn(text, control_seed(ds, kind))
            open(dest, "w", encoding="utf-8").write(ctl)
            report[f"{ds}_{kind}"] = {"seed": control_seed(ds, kind), "sha256": hashlib.sha256(ctl.encode()).hexdigest(), "source_sha256": hashlib.sha256(text.encode()).hexdigest()}
    return report


if __name__ == "__main__":
    print(json.dumps(generate_all(sys.argv[1]), indent=1))
