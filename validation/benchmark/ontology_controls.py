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



def _label_of(body: str):
    m = re.search(r'<rdfs:label[^>]*>([^<]*)</rdfs:label>', body)
    return m.group(1) if m else None


def conventional_groups(X, sizes: List[int]) -> List[List[int]]:
    """Agrupamento guiado SÓ por |ρ de Spearman| em ``X`` (desenvolvimento, sem rótulos): para cada tamanho-alvo (decrescente) semeia com o par mais correlacionado
    ainda livre e cresce pelo vizinho de maior |ρ| médio ao grupo; determinístico (empates pelo índice). Devolve listas de índices de coluna."""
    from core.semantic_coherence import spearman_matrix
    X = np.asarray(X, dtype=float)
    rho = np.abs(spearman_matrix(X))
    np.fill_diagonal(rho, 0.0)
    free = list(range(X.shape[1]))
    groups: List[List[int]] = []
    for size in sorted(sizes, reverse=True):
        size = min(int(size), len(free))
        if size <= 0:
            groups.append([])
            continue
        if size == 1 or len(free) == 1:
            seed = max(free, key=lambda i: (rho[i, free].mean() if len(free) > 1 else 0.0, -i))
            members = [seed]
        else:
            sub = rho[np.ix_(free, free)]
            a, b = np.unravel_index(int(np.argmax(sub)), sub.shape)
            members = [free[a], free[b]] if a != b else [free[a]]
        for m in members:
            free.remove(m)
        while len(members) < size and free:
            nxt = max(free, key=lambda i: (rho[i, members].mean(), -i))
            members.append(nxt)
            free.remove(nxt)
        groups.append(members)
    return groups


def conventional_ontology(text: str, X_dev, column_names: List[str]) -> str:
    """Controlo de ENGENHARIA CONVENCIONAL (Manifest v2/3f): mesmo nº e tamanhos de grupos da ontologia, mas formados só por correlação de Spearman em ``X_dev``
    (nunca o OWL, nunca rótulos, nunca o teste), e SEM relações derivadas declaradas; passa pelo mesmo pipeline de agregados/seleção (é uma TBox no mesmo formato).
    Propriedades sem coluna correspondente (rótulo ausente nos dados) mantêm o domínio original e contam-se em ``unmatched`` (ver testes)."""
    names, info = _blocks(text)
    from collections import Counter
    dom_sizes = Counter(i["domain"] for i in info.values())
    ordered = sorted(dom_sizes.items(), key=lambda kv: (-kv[1], kv[0]))
    col_index = {n: j for j, n in enumerate(column_names)}
    matched = {n: col_index[_label_of(info[n]["body"])] for n in names if _label_of(info[n]["body"]) in col_index}
    cols = sorted(set(matched.values()))
    sizes = [min(sz, len(cols)) for _, sz in ordered]
    # só as propriedades com coluna entram no agrupamento; o tamanho de cada grupo desconta as não casadas desse domínio
    unmatched_by_dom = Counter(info[n]["domain"] for n in names if n not in matched)
    target = [max(0, sz - unmatched_by_dom.get(dom, 0)) for dom, sz in ordered]
    sub = np.asarray(X_dev, dtype=float)[:, cols]
    groups = conventional_groups(sub, target)
    col_to_prop = {j: n for n, j in matched.items()}
    per = {}
    for (dom, _), members in zip(ordered, groups):
        for k in members:
            per[col_to_prop[cols[k]]] = dom
    out = {}
    for n in names:
        out[n] = (per.get(n, info[n]["domain"]), [])
    return _apply(text, out, "CONVENCIONAL (engenharia guiada por correlação)")


DATASETS = {"iris": 0, "wine": 1, "breast_cancer": 2, "digits": 3, "german_credit": 4, "adult": 5, "synthetic_latent": 6}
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
