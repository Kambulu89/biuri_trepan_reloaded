"""Cenários sintéticos E1/E2 da 4.1-c e respetivas OWL (docs/v4_nextgen/PREREGISTO_V4_41C.md §4), mais os controlos.

E1: conceitos (somas ponderadas) sem correlação interna. E2: intervalos ou disjunções afirmados na OWL.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

OWL_DIR = Path(__file__).resolve().parent / "ontologies" / "v41c"
FLIP = 0.05
EVAL_ROWS = 5000
CROSS_RHO = 0.6
N_CONCEPTS, CONCEPT_SIZE = 8, 3
E1_GRID = tuple((n, k, c) for n in (300, 900) for k in (2, 3) for c in (0, 1))
E2_GRID = tuple((n, d, a) for n in (300, 900) for d in (12, 24) for a in ("interval", "disjoint"))


_UNITS = ("Boiler", "Condenser", "Turbine", "Pump", "Reactor", "Dryer", "Mixer", "Furnace", "Chiller", "Compressor", "Separator", "Evaporator")
_QUANTITIES = ("pressure", "flow", "temperature")


def names(d: int, size: int) -> list:
    """Nomes fictícios de domínio (o quality gate rejeita nomes genéricos como ``x00``): um conceito por equipamento."""
    return [f"{_UNITS[i // size].lower()}_{_QUANTITIES[i % size]}" for i in range(d)]


def study_names(study: str, d: int) -> list:
    return names(d, CONCEPT_SIZE if study == "e1" else 2)


def _streams(seed, tag, *cfg):
    return [np.random.default_rng(s) for s in np.random.SeedSequence([int(seed), tag, *map(int, cfg)]).spawn(3)]


def _flip(rng, y, k):
    f = rng.random(len(y)) < FLIP
    return np.where(f, (y + rng.integers(1, k, len(y))) % k, y)


def make_e1(cfg, seed: int):
    """(X, y, n_treino): treino e depois EVAL_ROWS linhas independentes com os mesmos pesos."""
    n, k, cross = cfg
    rw, rt, re = _streams(seed, 0x41C1, n, k, cross)
    A = rw.uniform(0.5, 1.5, (N_CONCEPTS, CONCEPT_SIZE)) * rw.choice([-1.0, 1.0], (N_CONCEPTS, CONCEPT_SIZE))
    A /= np.linalg.norm(A, axis=1, keepdims=True)

    def draw(rng, m):
        E = rng.normal(size=(m, N_CONCEPTS, CONCEPT_SIZE))
        if cross:                                    # cada fator é partilhado por variáveis de três conceitos diferentes
            F = rng.normal(size=(m, N_CONCEPTS))
            for g, i in itertools.product(range(N_CONCEPTS), range(CONCEPT_SIZE)):
                E[:, g, i] = np.sqrt(CROSS_RHO) * F[:, (g + 3 * i) % N_CONCEPTS] + np.sqrt(1 - CROSS_RHO) * E[:, g, i]
        c = np.einsum("mgi,gi->mg", E, A) > 0
        y = np.where(c[:, 0], c[:, 1] * 1, c[:, 2] * 1) if k == 2 else np.where(c[:, 0], np.where(c[:, 1], 0, 1), np.where(c[:, 2], 1, 2))
        return E.reshape(m, -1), _flip(rng, y, k)

    (Xt, yt), (Xe, ye) = draw(rt, n), draw(re, EVAL_ROWS)
    return np.vstack([Xt, Xe]), np.concatenate([yt, ye]), n


def e2_units(d: int):
    """(posição, escala) fixas de cada variável, com 2 casas decimais: são as que a OWL declara."""
    rng = np.random.default_rng([0x41C2, int(d)])
    return np.round(rng.uniform(-10, 10, d), 2), np.round(rng.uniform(0.5, 5.0, d), 2)


def make_e2(cfg, seed: int):
    n, d, axiom = cfg
    off, sc = e2_units(d)
    _, rt, re = _streams(seed, 0x41C2, n, d, axiom == "disjoint")

    def draw(rng, m):
        U = rng.uniform(-1, 1, (m, d))
        if axiom == "disjoint":
            for j in range(0, d, 2):
                bad = (U[:, j] > 0) & (U[:, j + 1] > 0)
                while bad.any():
                    U[bad, j:j + 2] = rng.uniform(-1, 1, (int(bad.sum()), 2))
                    bad = (U[:, j] > 0) & (U[:, j + 1] > 0)
        y = (((U[:, 0] > 0.2) ^ (U[:, 2] > -0.2)) | (U[:, 4] > 0.6)).astype(int)
        X = off + sc * U
        if axiom == "interval":
            X = np.clip(X, off - sc, off + sc)       # só arredondamento de vírgula flutuante
        else:
            X = np.where((U <= 0) & (X > off), off, X)
        return X, _flip(rng, y, 2)

    (Xt, yt), (Xe, ye) = draw(rt, n), draw(re, EVAL_ROWS)
    return np.vstack([Xt, Xe]), np.concatenate([yt, ye]), n


# ------------------------------------------------------------------------------------------------ OWL
_XSD = "http://www.w3.org/2001/XMLSchema#"


def _datatype(facets) -> str:
    body = "".join(f'<rdf:Description><xsd:{k} rdf:datatype="{_XSD}double">{v!r}</xsd:{k}></rdf:Description>' for k, v in facets)
    return (f'<rdfs:Datatype><owl:onDatatype rdf:resource="{_XSD}double"/><owl:withRestrictions rdf:parseType="Collection">{body}'
            "</owl:withRestrictions></rdfs:Datatype>")


def owl_text(kind: str) -> str:
    """``e1``, ``e2_interval_d12``, ``e2_disjoint_d24``, …"""
    if kind == "e1":
        d, size, axiom = N_CONCEPTS * CONCEPT_SIZE, CONCEPT_SIZE, None
    else:
        _, axiom, dd = kind.split("_")
        d, size = int(dd[1:]), 2
        off, sc = e2_units(d)
    nms = names(d, size)
    base = f"http://example.org/trepan-v41c/{kind}"
    out = [f'<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"\n'
           f' xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:xsd="{_XSD}" xml:base="{base}" xmlns="{base}#">\n<owl:Ontology rdf:about="{base}"/>']
    out += [f'<owl:Class rdf:about="#{_UNITS[g]}"/>' for g in range(d // size)]
    for j, nm in enumerate(nms):
        rng = f'<rdfs:range rdf:resource="{_XSD}double"/>'
        if axiom == "interval":
            rng = f"<rdfs:range>{_datatype([('minInclusive', float(off[j] - sc[j])), ('maxInclusive', float(off[j] + sc[j]))])}</rdfs:range>"
        out.append(f'<owl:DatatypeProperty rdf:about="#{nm}"><rdfs:label>{nm}</rdfs:label><rdfs:domain rdf:resource="#{_UNITS[j // size]}"/>'
                   f"{rng}</owl:DatatypeProperty>")
    if axiom == "disjoint":
        for j, nm in enumerate(nms):
            out.append(f'<owl:Class rdf:about="#High_{nm}"><owl:equivalentClass><owl:Restriction><owl:onProperty rdf:resource="#{nm}"/>'
                       f"<owl:someValuesFrom>{_datatype([('minExclusive', float(off[j]))])}</owl:someValuesFrom></owl:Restriction></owl:equivalentClass>"
                       + (f'<owl:disjointWith rdf:resource="#High_{nms[j + 1]}"/>' if j % 2 == 0 else "") + "</owl:Class>")
    return "\n".join(out) + "\n</rdf:RDF>\n"


OWL_KINDS = ("e1",) + tuple(f"e2_{a}_d{d}" for a in ("interval", "disjoint") for d in (12, 24))


def owl_path(kind: str) -> Path:
    return OWL_DIR / f"{kind}.owl"


def write_owls() -> None:
    OWL_DIR.mkdir(parents=True, exist_ok=True)
    for k in OWL_KINDS:
        owl_path(k).write_bytes(owl_text(k).encode("utf-8"))


# ------------------------------------------------------------------------------------------------ controlos
def labels_of(groups, d: int) -> list:
    out = [None] * d
    for g, idx in enumerate(groups):
        for j in idx:
            out[j] = f"G{g}"
    return out


def permuted_groups(groups, d: int, seed: int):
    """Permutação acoplada: a coluna j passa a transportar o conceito da coluna perm[j]; retenção de pares ≤ acaso."""
    from core.benchmark.semantic import select_destructive_permutation
    from core.v4.semantics import groups_from_labels
    lab = labels_of(groups, d)
    perm, meta = select_destructive_permutation(lab, seed)
    if not meta["met_criterion"]:
        raise RuntimeError("controlo permutado inválido")
    return groups_from_labels([lab[p] for p in perm]), {"retention": meta["retention"], "chance": meta["chance_retention"]}


def random_groups(groups, d: int, seed: int):
    """Partição aleatória com os mesmos tamanhos, sem critério de destruição."""
    from core.v4.semantics import groups_from_labels
    lab = labels_of(groups, d)
    return groups_from_labels([lab[p] for p in np.random.default_rng(seed).permutation(d)])


def spearman_groups(X, n_groups: int):
    from core.benchmark.semantic import ConventionalFeatureProvider
    nm = [f"c{j}" for j in range(X.shape[1])]
    found = ConventionalFeatureProvider(n_groups).build(X, nm).info.get("conventional_groups", [])
    return tuple(tuple(nm.index(v) for v in g) for g in found)


def oracle_gradient_groups(oracle, X, n_groups: int):
    """Controlo convencional forte: agrupa variáveis cujas derivadas das probabilidades do oráculo são proporcionais nas linhas de treino.
    Devolve (grupos, linhas consultadas ao oráculo)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from core.v4.semantics import groups_from_labels
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=0)
    cols = np.flatnonzero(sd > 1e-12)
    G = []
    for j in cols:
        hi, lo = X.copy(), X.copy()
        hi[:, j] += 0.1 * sd[j]
        lo[:, j] -= 0.1 * sd[j]
        G.append((np.asarray(oracle.predict_proba(hi)) - np.asarray(oracle.predict_proba(lo)))[:, :-1].ravel())
    G = np.asarray(G)
    norm = np.linalg.norm(G, axis=1, keepdims=True)
    G = G / np.where(norm > 0, norm, 1.0)
    D = np.clip(1.0 - np.abs(G @ G.T), 0.0, None)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    lab = fcluster(linkage(squareform(D, checks=False), method="average"), t=min(n_groups, len(cols)), criterion="maxclust")
    labels = [None] * X.shape[1]
    for j, c in zip(cols, lab):
        labels[j] = f"C{c}"
    return groups_from_labels(labels), int(2 * len(cols) * len(X))


def permuted_constraints(constraints, d: int, seed: int):
    """Axiomas nas colunas erradas: sem pontos fixos e sem conservar nenhum par disjunto."""
    pairs = {frozenset((a.feature, b.feature)) for x in constraints.disjunctions for a in x.left for b in x.right}
    for c in range(5000):
        p = np.random.default_rng([int(seed), c]).permutation(d)
        if (p != np.arange(d)).all() and not any(frozenset((int(p[a]), int(p[b]))) in pairs for a, b in map(tuple, pairs)):
            return constraints.permuted(p)
    raise RuntimeError("sem permutação válida")


def learned_constraints(X):
    """Controlo convencional de 1b, só do treino: mínimo/máximo de cada variável e quadrantes vazios com contagem esperada ≥ 5."""
    from core.v4.owl_projection import Condition, Disjunction, Interval, OwlConstraints
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    intervals = tuple(Interval(j, float(X[:, j].min()), float(X[:, j].max())) for j in range(d))
    tails = (0.5, 0.4, 0.3, 0.2)
    side = {(j, g, t): Condition(j, float(np.quantile(X[:, j], 1 - t if g else t)), g) for j in range(d) for g in (True, False) for t in tails}
    holds = {k: c.holds(X) for k, c in side.items()}
    found = []
    for i, j in itertools.combinations(range(d), 2):
        for gi, gj in itertools.product((True, False), repeat=2):
            best = None
            for ti, tj in itertools.product(tails, repeat=2):
                a, b = holds[(i, gi, ti)], holds[(j, gj, tj)]
                exp = a.sum() * b.sum() / n
                if exp >= 5 and not (a & b).any() and (best is None or exp > best[0]):
                    best = (exp, Disjunction((side[(i, gi, ti)],), (side[(j, gj, tj)],)))
            if best:
                found.append(best[1])
    return OwlConstraints(intervals, tuple(found))
