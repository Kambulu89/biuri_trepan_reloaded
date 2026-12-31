"""Contrafactuais pelos caminhos da própria árvore: a menor alteração que leva uma instância a uma regra de outra classe.

Cada regra é um conjunto de desigualdades lineares (cortes axiais, oblíquos e lados de folhas lineares) e de condições m-of-n. Procura-se o ponto
mais próximo (soma das alterações em desvios-padrão) com programação linear inteira mista, sem converter nem aproximar a árvore. Respeita os
imutáveis, os intervalos e as disjunções AFIRMADOS na OWL, a gama observada no treino e os valores observados das variáveis discretas.
Só usa dados de treino. Descreve o comportamento da árvore; não é uma relação causal.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from core.counterfactual_contract import validate_counterfactual_candidate
from core.plausible_counterfactuals import _discrete_columns
from counterfactuals.global_rules import GlobalRule, RuleCondition, extract_global_rules
from counterfactuals.solver_thread import on_solver_thread

METHOD = "TREE-PATH"
METHOD_LABEL = "Caminho da árvore + restrições OWL"
MARGINS = (1e-3, 1e-6)                   # folga além de cada limiar (fração da maior variação possível); a segunda só se a primeira não couber
SOLVER_SECONDS = 2.0                     # por regra de destino


class _Program:
    """Variáveis e restrições lineares acumuladas para ``scipy.optimize.milp``."""

    def __init__(self):
        self.low: List[float] = []
        self.high: List[float] = []
        self.cost: List[float] = []
        self.integer: List[int] = []
        self.rows: List[Tuple[Dict[int, float], float, float]] = []

    def variable(self, low, high, cost=0.0, integer=0) -> int:
        self.low.append(float(low)); self.high.append(float(high)); self.cost.append(float(cost)); self.integer.append(int(integer))
        return len(self.low) - 1

    def row(self, coefs: Dict[int, float], low=-np.inf, high=np.inf) -> None:
        self.rows.append((coefs, float(low), float(high)))

    def solve(self) -> Optional[np.ndarray]:
        entries = [(i, j, a) for i, (coefs, _l, _h) in enumerate(self.rows) for j, a in coefs.items()]
        A = coo_matrix(([a for *_ij, a in entries], ([i for i, *_ in entries], [j for _i, j, _a in entries])), shape=(len(self.rows), len(self.low)))
        constraints = LinearConstraint(A.tocsr(), [r[1] for r in self.rows], [r[2] for r in self.rows]) if self.rows else ()
        result = on_solver_thread(lambda: milp(np.asarray(self.cost), integrality=np.asarray(self.integer), bounds=Bounds(self.low, self.high),
                                               constraints=constraints, options={"time_limit": SOLVER_SECONDS}))
        return result.x


def _features_of(condition: RuleCondition):
    return [q[0] for q in condition.literals] if condition.kind == "m_of_n" else [j for j, _a in condition.linear_form()[0]]


class PathSearch:
    """Estado comum às várias regras de destino: gama, unidades (colunas do mesmo atributo), imutáveis e axiomas."""

    def __init__(self, X_train, *, immutable: Sequence[int] = (), blocks: Sequence[Sequence[int]] = (), state_columns: Sequence[int] = (),
                 constraints: Any = None, tick=None):
        self.tick = tick                                                             # chamada antes de cada procura; pode lançar para cancelar
        self.X = np.asarray(X_train, dtype=float)
        d = self.X.shape[1]
        units = [sorted({int(j) for j in b}) for b in blocks]
        used = {j for b in units for j in b}
        self.units = units + [[j] for j in range(d) if j not in used]
        locked = {int(j) for j in immutable}
        self.frozen = {j for b in self.units if locked & set(b) for j in b}
        self.states = {int(j) for j in state_columns}
        self.scale = np.std(self.X, axis=0) + 1e-9
        self.discrete = _discrete_columns(self.X)
        self.whole = np.all(np.abs(self.X - np.round(self.X)) < 1e-9, axis=0)
        self.low, self.high = self.X.min(axis=0), self.X.max(axis=0)
        self.intervals = tuple(getattr(constraints, "intervals", ()) or ())
        self.disjunctions = tuple(getattr(constraints, "disjunctions", ()) or ())
        self.patterns = {i: np.unique(self.X[:, b], axis=0) for i, b in enumerate(self.units) if self.discrete[b].all()}

    # ------------------------------------------------------------------------------------------------ um destino
    def _linear(self, program, column, x, coefs, greater, limit, margin, when=None) -> None:
        """``Σ a·x > limit`` (ou ``≤``), escrita como ``Σ a·Δ``; ``when``: binária que ativa a restrição."""
        merged: Dict[int, float] = {}
        for j, a in coefs:
            merged[j] = merged.get(j, 0.0) + float(a)
        rest = float(limit) - sum(a * x[j] for j, a in merged.items())
        reach = {j: a * self.scale[j] for j, a in merged.items()}                    # as variáveis são alterações em desvios-padrão
        size = max((abs(a) * max(program.high[column[j]] - program.low[column[j]], 1e-12) for j, a in reach.items()), default=1.0) or 1.0
        sign = -1.0 if greater else 1.0                                              # tudo como «≤»
        row = {column[j]: sign * a / size for j, a in reach.items()}
        bound = sign * rest / size - margin
        if when is not None:
            top = sum(max(a * program.low[v], a * program.high[v]) for v, a in row.items())
            slack = max(0.0, top - bound)
            row[when] = row.get(when, 0.0) + slack
            bound += slack
        program.row(row, high=bound)

    def _rule(self, program, column, x, condition: RuleCondition, margin) -> None:
        if condition.kind != "m_of_n":
            coefs, limit = condition.linear_form()
            self._linear(program, column, x, coefs, condition.operator == ">", limit, margin)
            return
        n = len(condition.literals)
        need = n - int(condition.m) + 1 if condition.negated else int(condition.m)
        chosen = []
        for j, _name, op, threshold in condition.literals:
            b = program.variable(0, 1, integer=1)
            self._linear(program, column, x, [(int(j), 1.0)], (op == ">") != condition.negated, threshold, margin, when=b)
            chosen.append(b)
        program.row({b: 1.0 for b in chosen}, low=need)

    def nearest(self, x, rule: GlobalRule, margin: float) -> Optional[np.ndarray]:
        """O ponto mais próximo de ``x`` dentro da regra, ou ``None`` se as restrições não o permitirem."""
        x = np.asarray(x, dtype=float).ravel()
        low, high = np.minimum(self.low, x), np.maximum(self.high, x)
        for i in self.intervals:                                                     # só restringe o que a instância já cumpre
            if not i.violated(x.reshape(1, -1))[0]:
                j = int(i.feature)
                low[j] = low[j] if i.low is None else max(low[j], i.low)
                high[j] = high[j] if i.high is None else min(high[j], i.high)
        frozen = set(self.frozen) | self.states
        for b in self.units:
            state = [j for j in b if j in self.states]
            if any(x[j] != 0.0 for j in state):                                      # valor ausente: o atributo inteiro fica como está
                frozen |= set(b)
        live = [d for d in self.disjunctions if not d.violated(x.reshape(1, -1))[0]]
        used = {int(j) for c in rule.conditions for j in _features_of(c)} | {int(c.feature) for d in live for c in d.left + d.right}
        for b in self.units:                                                         # mudar o que a regra não usa só custa: fixá-lo dá o mesmo ótimo
            if not used & set(b):
                frozen |= set(b)
        program = _Program()
        column = {j: program.variable(0, 0) if j in frozen else program.variable((low[j] - x[j]) / self.scale[j], (high[j] - x[j]) / self.scale[j])
                  for j in range(len(x))}
        for j in column:
            if j not in frozen:
                size = program.variable(0, np.inf, cost=1.0)
                program.row({size: 1.0, column[j]: -1.0}, low=0.0)
                program.row({size: 1.0, column[j]: 1.0}, low=0.0)
        for i, b in enumerate(self.units):
            free = [j for j in b if j not in frozen]
            if not free:
                continue
            whole = len(b) == 1 and self.whole[b[0]] and abs(x[b[0]] - round(x[b[0]])) < 1e-9
            if whole and i in self.patterns and len(np.union1d(self.patterns[i], x[b])) == round(high[b[0]] - low[b[0]]) + 1:
                step = program.variable(low[b[0]] - x[b[0]], high[b[0]] - x[b[0]], integer=1)      # todos os inteiros da gama observados: um inteiro basta
                program.row({column[b[0]]: 1.0, step: -1.0 / self.scale[b[0]]}, 0.0, 0.0)
            elif i in self.patterns:                                                 # discretas: só combinações observadas (ou a da instância)
                fixed = [k for k, j in enumerate(b) if j in frozen]
                options = np.unique(np.vstack([self.patterns[i], x[b]]), axis=0)
                options = options[np.all(options[:, fixed] == x[b][fixed], axis=1)]
                pick = [program.variable(0, 1, integer=1) for _ in options]
                program.row({v: 1.0 for v in pick}, low=1.0, high=1.0)
                for k, j in enumerate(b):
                    if j in free:
                        program.row({column[j]: 1.0, **{v: -(o[k] - x[j]) / self.scale[j] for v, o in zip(pick, options) if o[k] != x[j]}}, 0.0, 0.0)
            else:
                for j in free:
                    if self.whole[j] and abs(x[j] - round(x[j])) < 1e-9:
                        step = program.variable(np.ceil(low[j] - x[j]), np.floor(high[j] - x[j]), integer=1)
                        program.row({column[j]: 1.0, step: -1.0 / self.scale[j]}, 0.0, 0.0)
        for condition in rule.conditions:
            self._rule(program, column, x, condition, margin)
        for d in live:
            escape = []
            for c in d.left + d.right:                                               # pelo menos uma condição suficiente deixa de se cumprir
                b = program.variable(0, 1, integer=1)
                self._linear(program, column, x, [(int(c.feature), 1.0)], not c.greater, c.threshold, margin, when=b)
                escape.append(b)
            program.row({b: 1.0 for b in escape}, low=1.0)
        solution = program.solve()
        if solution is None:
            return None
        delta = np.array([solution[column[j]] for j in range(len(x))])
        out = np.where(np.abs(delta) < 1e-7, x, x + delta * self.scale)
        exact = self.whole & (np.abs(x - np.round(x)) < 1e-9)
        out[exact] = np.round(out[exact])
        for i, observed in self.patterns.items():                                    # valor observado exato, sem o erro numérico do solver
            b = self.units[i]
            if np.any(out[b] != x[b]):
                out[b] = observed[int(np.argmin(np.abs((observed - out[b]) / self.scale[b]).sum(axis=1)))]
        return out

    def valid(self, x, row) -> bool:
        """O resultado não contradiz nenhum axioma que a instância cumpria."""
        x, row = np.asarray(x, dtype=float).reshape(1, -1), np.asarray(row, dtype=float).reshape(1, -1)
        return all(a.violated(x)[0] or not a.violated(row)[0] for a in self.intervals + self.disjunctions)

    def reach(self, tree, x, rule: GlobalRule) -> Optional[np.ndarray]:
        """Como ``nearest``, mas confirmado: a regra cumpre-se, a árvore prevê a classe da regra e nenhuma restrição é violada."""
        if self.tick is not None:
            self.tick()
        for margin in MARGINS:
            row = self.nearest(x, rule, margin)
            if row is not None and all(c.matches(row) for c in rule.conditions) and self.valid(x, row) \
                    and np.asarray(tree.predict(row.reshape(1, -1)))[0] == rule.predicted_class:
                return row
        return None


def rule_of(rules: Sequence[GlobalRule], x) -> GlobalRule:
    """A regra que a instância cumpre (exatamente uma)."""
    x = np.asarray(x, dtype=float).ravel()
    return next(r for r in rules if all(c.matches(x) for c in r.conditions))


def _changes(names, x, row) -> List[Dict[str, Any]]:
    return [{"feature": names[j], "original": float(x[j]), "counterfactual": float(row[j])} for j in np.flatnonzero(row != x)]


def tree_path_counterfactuals(tree, X_train, x, *, feature_names: Sequence[str], semantics=None, extra_immutable: Sequence[int] = (), desired=None,
                              blocks: Sequence[Sequence[int]] = (), missing: Sequence[int] = (), oracle=None, max_results: int = 5, tick=None) -> Dict[str, Any]:
    """A mesma estrutura de ``core.v4.owl_counterfactuals.owl_counterfactuals``, com a regra de partida e a de chegada de cada candidato."""
    from core.v4.owl_counterfactuals import _density_limit
    X, x = np.asarray(X_train, dtype=float), np.asarray(x, dtype=float).ravel()
    names = [str(n) for n in feature_names]
    constraints = semantics.constraints if semantics is not None else None
    owl_immutable = tuple(semantics.immutable) if semantics is not None else ()
    search = PathSearch(X, immutable=sorted({*owl_immutable, *map(int, extra_immutable)}), blocks=blocks, state_columns=missing, constraints=constraints,
                        tick=tick)
    rules = extract_global_rules(tree, names)
    factual = rule_of(rules, x)
    source = factual.predicted_class
    if desired is not None and desired == source:
        raise ValueError("A classe pretendida já é a prevista.")
    targets = [r for r in rules if (r.predicted_class != source if desired is None else r.predicted_class == desired)]
    limit, reference = _density_limit(X), X / search.scale
    found, unreachable = [], 0
    for rule in targets:
        row = search.reach(tree, x, rule)
        if row is None:
            unreachable += 1
            continue
        distance = float(np.linalg.norm((row - x) / search.scale))
        near = float(np.min(np.linalg.norm(reference - row / search.scale, axis=1)))
        check = validate_counterfactual_candidate(tree, x, row, expected_n_features=len(names), minimum_confidence=0.0, semantic_valid=True,
                                                  density_ok=near <= limit)
        found.append({"x": row, "changed": [b for b in search.units if np.any(row[b] != x[b])], "distance": distance, "manifold_distance": near,
                      "plausibility": float(np.exp(-near) * np.exp(-0.15 * distance)), "prediction": rule.predicted_class, "contract": check,
                      "changes": _changes(names, x, row), "factual_rule": factual, "rule": rule,
                      "oracle_prediction": None if oracle is None else np.asarray(oracle.predict(row.reshape(1, -1)))[0]})
    found.sort(key=lambda c: (len(c["changed"]), c["distance"]))
    axioms = search.intervals + search.disjunctions
    audit = {"scope": "training_only", "test_used": False, "method": "tree_path_minimal_change", "source_class": source, "target_rules": len(targets),
             "unreachable_rules": unreachable, "immutable": [names[j] for j in sorted(search.frozen)], "owl_axioms_asserted": len(axioms),
             "owl_axioms_applied": sum(not a.violated(x.reshape(1, -1))[0] for a in axioms), "owl_immutable": [names[j] for j in owl_immutable],
             "user_immutable": [names[int(j)] for j in extra_immutable], "owl_source": getattr(semantics, "source", "none"),
             "owl_reason": getattr(semantics, "reason", "")}
    accepted = [c for c in found if c["contract"]["accepted"]]
    rejected = [c for c in found if not c["contract"]["accepted"]]
    audit.update(generated=min(len(accepted), int(max_results)), rejected_by_contract=len(rejected))
    return {"method": METHOD, "prediction": source, "factual_rule": factual, "candidates": accepted[: int(max_results)], "rejected": rejected, "audit": audit}


def rule_transition(tree, search: PathSearch, feature_names: Sequence[str], rows_per_rule: int = 3):
    """``transition`` para as regras globais: um caso real de treino da regra factual que chega à regra de destino com as restrições pedidas."""
    names, X = [str(n) for n in feature_names], search.X
    members: Dict[str, np.ndarray] = {}

    def transition(factual: GlobalRule, target: GlobalRule) -> Optional[Dict[str, Any]]:
        if factual.rule_id not in members:
            members[factual.rule_id] = np.flatnonzero([all(c.matches(r) for c in factual.conditions) for r in X])
        best = None
        for i in members[factual.rule_id][:: max(1, len(members[factual.rule_id]) // rows_per_rule)][:rows_per_rule]:
            row = search.reach(tree, X[i], target)
            if row is not None:
                distance = float(np.linalg.norm((row - X[i]) / search.scale))
                if best is None or distance < best["distance"]:
                    best = {"training_row": int(i), "distance": distance, "changes": _changes(names, X[i], row)}
        return best

    return transition


__all__ = ["METHOD", "METHOD_LABEL", "PathSearch", "tree_path_counterfactuals", "rule_transition", "rule_of"]
