"""1b (v4, trilha R): projeção das consultas sintéticas sob mundo aberto (OWA) — docs/v4_nextgen/PREREGISTO_V4_41C.md §2.2.

Só há violação quando a linha CONTRADIZ o que está afirmado na OWL:
* intervalo: valor fora das facetas do ``rdfs:range`` da propriedade;
* disjunção: a linha cumpre as condições SUFICIENTES afirmadas (``owl:equivalentClass``) de duas classes disjuntas.
O que não é afirmado não restringe: ``rdfs:subClassOf`` (só condição necessária), cardinalidades, classes sem definição sobre valores.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

MAX_PASSES = 10              # passagens da correção de disjunções (uma correção pode ativar outra)
REDRAW_ROUNDS = 8            # rondas de novo sorteio das consultas que deixam de cumprir o caminho


@dataclass(frozen=True)
class Interval:
    feature: int
    low: Optional[float] = None
    high: Optional[float] = None

    def violated(self, X) -> np.ndarray:
        v = X[:, self.feature]
        out = np.zeros(len(X), dtype=bool)
        if self.low is not None:
            out |= v < self.low
        if self.high is not None:
            out |= v > self.high
        return out


@dataclass(frozen=True)
class Condition:
    """``x > t`` (greater) ou ``x < t``; ``inclusive`` acrescenta a igualdade."""

    feature: int
    threshold: float
    greater: bool
    inclusive: bool = False

    def holds(self, X) -> np.ndarray:
        v = X[:, self.feature]
        if self.greater:
            return v >= self.threshold if self.inclusive else v > self.threshold
        return v <= self.threshold if self.inclusive else v < self.threshold

    def nearest_outside(self) -> float:
        """O valor mais próximo que já não cumpre a condição."""
        if not self.inclusive:
            return self.threshold
        return float(np.nextafter(self.threshold, -np.inf if self.greater else np.inf))


@dataclass(frozen=True)
class Disjunction:
    """Duas classes disjuntas; cada uma é a conjunção das suas condições suficientes."""

    left: Tuple[Condition, ...]
    right: Tuple[Condition, ...]

    def violated(self, X) -> np.ndarray:
        out = np.ones(len(X), dtype=bool)
        for c in self.left + self.right:
            out &= c.holds(X)
        return out


@dataclass(frozen=True)
class OwlConstraints:
    intervals: Tuple[Interval, ...] = ()
    disjunctions: Tuple[Disjunction, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.intervals or self.disjunctions)

    @property
    def axioms(self) -> tuple:
        return self.intervals + self.disjunctions

    def violated(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros(len(X), dtype=bool)
        for a in self.axioms:
            out |= a.violated(X)
        return out

    def applicable(self, X, min_coverage: float) -> Tuple["OwlConstraints", list]:
        """(axiomas cumpridos por ≥ ``min_coverage`` das linhas de treino, cobertura dos ignorados)."""
        X = np.asarray(X, dtype=float)
        ok = [float(np.mean(~a.violated(X))) for a in self.axioms]
        n = len(self.intervals)
        keep = lambda axs, cov: tuple(a for a, c in zip(axs, cov) if c >= min_coverage)
        return OwlConstraints(keep(self.intervals, ok[:n]), keep(self.disjunctions, ok[n:])), [c for c in ok if c < min_coverage]

    def permuted(self, perm: Sequence[int]) -> "OwlConstraints":
        """Os mesmos axiomas ligados às colunas erradas (controlo acoplado)."""
        p = [int(v) for v in perm]
        move = lambda c: Condition(p[c.feature], c.threshold, c.greater, c.inclusive)
        return OwlConstraints(tuple(Interval(p[i.feature], i.low, i.high) for i in self.intervals),
                              tuple(Disjunction(tuple(map(move, d.left)), tuple(map(move, d.right))) for d in self.disjunctions))

    def project(self, X, scale, observed: Optional[Dict[int, np.ndarray]] = None) -> np.ndarray:
        """Menor alteração (em desvios-padrão) que elimina as contradições. ``observed``: valores admissíveis das variáveis discretas."""
        Z = np.array(X, dtype=float, copy=True)
        observed = observed or {}
        for _ in range(MAX_PASSES):
            if not self.violated(Z).any():
                break
            for a in self.intervals:
                rows = np.flatnonzero(a.violated(Z))
                if len(rows):
                    target = np.clip(Z[rows, a.feature], a.low, a.high)
                    vals = observed.get(a.feature)
                    if vals is not None:
                        inside = vals[~a.violated(np.column_stack([np.zeros((len(vals), a.feature)), vals]))]
                        if len(inside):
                            target = inside[np.abs(inside[None, :] - target[:, None]).argmin(axis=1)]
                    Z[rows, a.feature] = target
            for d in self.disjunctions:
                rows = np.flatnonzero(d.violated(Z))
                if not len(rows):
                    continue
                conds = d.left + d.right
                targets, costs = [], []
                for c in conds:
                    t = np.full(len(rows), c.nearest_outside())
                    vals = observed.get(c.feature)
                    if vals is not None:
                        out = vals[~c.holds(np.column_stack([np.zeros((len(vals), c.feature)), vals]))]
                        t = out[np.abs(out[None, :] - t[:, None]).argmin(axis=1)] if len(out) else np.full(len(rows), np.nan)
                    targets.append(t)
                    costs.append(np.nan_to_num(np.abs(t - Z[rows, c.feature]) / scale[c.feature], nan=np.inf))
                pick = np.argmin(np.vstack(costs), axis=0)
                for i, c in enumerate(conds):
                    m = pick == i
                    good = m & np.isfinite(targets[i])
                    Z[rows[good], c.feature] = targets[i][good]
        return Z


class OwlProjectionMixin:
    """Projeta as consultas do sorteio de nó. Sem axiomas aplicáveis ao treino, delega sem tocar em nada (estado S2)."""

    _v4_constraints = OwlConstraints()

    def fit(self, X, *args, **kwargs):
        A = np.asarray(X, dtype=float)
        active, skipped = self._v4_constraints.applicable(A, self._v4_options.owl_min_coverage)
        self._v4_active = active
        sd = np.nanstd(np.where(np.isfinite(A), A, np.nan), axis=0)
        self._v4_proj_scale = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        self.v4_projection_audit_ = {"axioms_asserted": len(self._v4_constraints.axioms), "axioms_applied": len(active.axioms),
                                     "skipped_coverage": skipped, "queries": 0, "violating": 0, "projected_used": 0, "redrawn": 0,
                                     "left_unprojected": 0}
        return super().fit(X, *args, **kwargs)

    def _draw_membership_queries(self, model, n, constraints, node):
        rows = super()._draw_membership_queries(model, n, constraints, node)
        if not self._v4_active or len(rows) == 0:
            return rows
        a = self.v4_projection_audit_
        observed = {j: np.asarray(f.values, dtype=float) for j, f in enumerate(self.global_distribution_model_.features_) if f.discrete}
        out = np.array(rows, dtype=float, copy=True)
        a["queries"] += len(out)
        pending, batch, first = np.arange(len(out)), out.copy(), True
        for _ in range(REDRAW_ROUNDS + 1):
            bad = self._v4_active.violated(batch)
            fixed = batch.copy()
            if bad.any():
                fixed[bad] = self._v4_active.project(batch[bad], self._v4_proj_scale, observed)
            ok = ~self._v4_active.violated(fixed) & constraints.accepts(fixed)
            if first:
                a["violating"] += int(bad.sum())
                first = False
            a["projected_used"] += int((bad & ok).sum())
            out[pending[ok]] = fixed[ok]
            pending = pending[~ok]
            if not len(pending):
                break
            if _ < REDRAW_ROUNDS:
                a["redrawn"] += len(pending)
                batch = np.asarray(super()._draw_membership_queries(model, len(pending), constraints, node), dtype=float)
        a["left_unprojected"] += len(pending)            # ``out`` conserva aí o sorteio original (cumpre sempre o caminho)
        return out


# ------------------------------------------------------------------------------------------------ leitura da OWL
def _facet_conditions(datatype, feature: int) -> Tuple[Condition, ...]:
    out = []
    for attr, greater, inclusive in (("min_inclusive", True, True), ("min_exclusive", True, False),
                                     ("max_inclusive", False, True), ("max_exclusive", False, False)):
        v = getattr(datatype, attr, None)
        if v is not None:
            out.append(Condition(feature, float(v), greater, inclusive))
    return tuple(out)


def _sufficient_conditions(expression, columns: Dict[str, int]) -> Optional[Tuple[Condition, ...]]:
    """Condições de ``∃p.[facetas]`` (ou de uma conjunção delas) sobre colunas conhecidas; ``None`` se houver algo que não se saiba avaliar."""
    from owlready2 import SOME, And, ConstrainedDatatype, Restriction
    if isinstance(expression, And):
        parts = [_sufficient_conditions(e, columns) for e in expression.Classes]
        return None if any(p is None for p in parts) else tuple(itertools.chain.from_iterable(parts))
    if isinstance(expression, Restriction) and expression.type == SOME and isinstance(expression.value, ConstrainedDatatype):
        j = columns.get(getattr(expression.property, "name", None))
        return None if j is None else (_facet_conditions(expression.value, j) or None)
    return None


def constraints_from_ontology(ontology, graph, feature_names: Sequence[str]) -> OwlConstraints:
    """Restrições afirmadas que se aplicam às colunas (``graph``: ``OntologySemanticGraph`` com os emparelhamentos aceites)."""
    names = [str(n) for n in feature_names]
    columns, intervals = {}, []
    for j, nm in enumerate(names):
        entity = graph.entity_for_feature(nm)
        if entity is not None:
            columns.setdefault(str(entity), j)
        low, high = graph.feature_bounds(nm)
        if low is not None or high is not None:
            intervals.append(Interval(j, low, high))
    disjoint = set()
    for axiom in ontology.disjoint_classes():
        for a, b in itertools.combinations(list(axiom.entities), 2):
            disjoint.add(frozenset((a, b)))
    defined = []
    for cls in sorted(ontology.classes(), key=lambda c: str(c.name)):
        for expression in cls.equivalent_to:
            conds = _sufficient_conditions(expression, columns)
            if conds:
                defined.append((cls, conds))
    disjunctions = []
    for (a, ca), (b, cb) in itertools.combinations(defined, 2):
        if a is not b and any(frozenset((u, v)) in disjoint for u in a.ancestors() for v in b.ancestors()):
            disjunctions.append(Disjunction(ca, cb))
    return OwlConstraints(tuple(intervals), tuple(disjunctions))
