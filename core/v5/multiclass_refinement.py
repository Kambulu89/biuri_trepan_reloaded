"""Frente 2 da v4.5 (NÃO ontológica): refinamento sem poda e folhas suaves multiclasse (docs/v5/PLANO_V5.md §4).

**Refinamento.** A árvore da v4 cresce primeiro, sem alterações. Depois só se acrescentam expansões:
1. prioridade ``Reach(n)·E(n)``, com ``E`` = desacordo com o Oracle em consultas novas da folha, medido só quando ``Reach(n)`` ainda pode
   ser a maior prioridade;
2. a melhor divisão procura-se com o mesmo algoritmo e o mesmo tamanho de amostra da v4;
3. a expansão só fica se, noutras consultas novas, o erro descer com limite inferior unilateral a 95 % acima de zero e se o ganho de
   informação pagar os bits do teste e da folha extra (MDL).
Uma expansão recusada não deixa rasto: sem aceitações, a árvore e as folhas são as da v4. Todas as consultas contam em ``membership_queries_``.
Orçamento: ``refined_budget``; o braço de controlo ``v4+nós`` recebe os mesmos nós e consultas sem o mecanismo.

**Folhas suaves.** Só em multiclasse e só nas folhas que a v4 deixa constantes por falta de linhas reais: regressão multinomial esparsa nas
probabilidades do Oracle, encolhida para a do nó-pai. O suporte exigido depende das variáveis usadas e não do nº de classes.

Rótulos reais e teste nunca entram. Todas as constantes são globais.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from core.sparse_leaf_mdl import _EPS, LeafChoice, _ce_bits, _fit_linear, _folds, _Linear, _softmax_ref
from core.trepan_original import StopReason, _information_gain, _Node
from core.v4.sparse_leaf_v2 import SparseLeafV2, SparseLeafV2Mixin, balanced_accuracy, test_bits

Z95 = 1.6448536269514722
SHRINK = (0.01, 0.1, 1.0)                 # peso do encolhimento para o nó-pai, escolhido fora da dobra
TEMPERATURES = (0.5, 0.7, 1.0, 1.4, 2.0)


def refined_budget(max_nodes: int, max_queries: int, fraction: float) -> Tuple[int, int]:
    """(nós, consultas) totais do refinamento, e também do controlo ``v4+nós``."""
    return int(max_nodes) + 2 * int(fraction * int(max_nodes) / 2), int(round(int(max_queries) * (1.0 + fraction)))


def lower_bound_of_improvement(before: np.ndarray, after: np.ndarray) -> float:
    """Limite inferior unilateral a 95 % da descida do erro, emparelhada linha a linha."""
    d = np.asarray(before, dtype=float) - np.asarray(after, dtype=float)
    return float(d.mean() - Z95 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else -1.0


class RefinementMixin:
    """Fica imediatamente acima do Original: os mecanismos da v4 (amostrador, oblíquos, folhas) aplicam-se também às expansões novas."""

    def fit(self, X, y=None, *, oracle=None, **kwargs):
        if oracle is None:
            raise ValueError("o refinamento exige o oráculo (mede o desacordo em consultas novas).")
        super().fit(X, y=y, oracle=oracle, **kwargs)
        base = int(self.max_queries)
        nodes, queries = refined_budget(self.max_nodes, base, self._v5_options.refine_fraction)
        self.oracle_, self.max_queries = oracle, queries
        try:
            self._refine(nodes - int(self.max_nodes))
        finally:
            self.oracle_, self.max_queries = None, base
        return self

    def _fresh(self, node, n: int):
        """``n`` consultas novas do nó com o rótulo do Oracle, ou ``None`` se não couberem no orçamento ou a região for impossível de amostrar."""
        if self.membership_queries_ + n > int(self.max_queries):
            return None
        try:
            Q = self._draw_membership_queries(node.parent_model or self.global_distribution_model_, n, node.constraints, node)
        except RuntimeError:
            return None
        self.membership_queries_ += len(Q)
        return Q, np.asarray(self.oracle_.predict(Q))

    def _label(self, node):
        return self.classes_[int(np.argmax(node.distribution))]

    def _refine(self, extra_nodes: int) -> None:
        o, queue, serial = self._v5_options, [], itertools.count()
        a: Dict[str, Any] = {"extra_nodes_allowed": int(extra_nodes), "extra_nodes_used": 0, "leaves_measured": 0, "tried": 0, "accepted": 0,
                             "rejected_no_split": 0, "rejected_mdl": 0, "rejected_validation": 0, "stopped_by_queries": False,
                             "queries": 0, "uses_real_labels": False, "expansions": []}
        self.v5_refinement_audit_ = a
        start = int(self.membership_queries_)

        def push(node):                                                           # por medir: vale o alcance, que majora ``Reach·E``
            if node.reach > 0 and (self.max_depth is None or node.depth < self.max_depth):
                heapq.heappush(queue, (-node.reach, next(serial), node, False))

        def measure(node):
            out = self._fresh(node, o.refine_priority_queries)
            if out is None:
                return
            a["leaves_measured"] += 1
            error = float(np.mean(out[1] != self._label(node)))
            if error > 0:
                heapq.heappush(queue, (-node.reach * error, next(serial), node, True))

        for leaf in [n for n in self.iter_nodes() if n.is_leaf]:
            push(leaf)
        next_id = 1 + max(int(self.nodes_created_) - 1, max(n.node_id for n in self.iter_nodes()))
        while queue and a["extra_nodes_used"] + 2 <= extra_nodes:
            if self.membership_queries_ + o.refine_accept_queries >= int(self.max_queries):
                a["stopped_by_queries"] = True
                break
            _, _, node, measured = heapq.heappop(queue)
            if not measured:                                                      # só se mede quem ainda pode ser o primeiro
                measure(node)
                continue
            a["tried"] += 1
            children = self._try_expand(node, next_id, a)
            if children is None:
                continue
            next_id += 2
            a["accepted"] += 1
            a["extra_nodes_used"] += 2
            for child in children:
                push(child)
        a["queries"] = int(self.membership_queries_) - start
        self.node_count_ = self._count_nodes(self.root_)
        self.oracle_query_count_ = int(len(self.root_.real_X) + self.membership_queries_)

    def _try_expand(self, node, next_id: int, a) -> Optional[tuple]:
        saved = {k: getattr(node, k) for k in ("query_X", "query_y", "stats")}
        node.stats = dict(node.stats)
        children = None
        try:
            children = self._expansion(node, next_id, a)
        finally:
            if children is None:
                for k, v in saved.items():
                    setattr(node, k, v)
        if children is None:
            return None
        if len(saved["query_X"]):                                                 # as consultas anteriores continuam a servir as folhas
            node.query_X = np.vstack([saved["query_X"], node.query_X]) if len(node.query_X) else saved["query_X"]
            node.query_y = np.concatenate([saved["query_y"], node.query_y]) if len(node.query_y) else saved["query_y"]
        return children

    def _expansion(self, node, next_id: int, a) -> Optional[tuple]:
        try:
            X, y, local_model = self._decision_sample(node)
        except RuntimeError:
            a["rejected_no_split"] += 1
            return None
        if len(y) < 2 * int(self.min_samples_leaf) or len(np.unique(y)) < 2:
            a["rejected_no_split"] += 1
            return None
        self._soft_ctx_ = self._soft_context(X, y)
        try:
            best = self._best_mofn(X, y)
        except (FloatingPointError, ZeroDivisionError, ValueError):
            best = None
        finally:
            self.__dict__.pop("_soft_ctx_", None)
        mask = None if best is None else best[0].evaluate(X)
        if best is None or min(mask.sum(), (~mask).sum()) < int(self.min_samples_leaf):
            a["rejected_no_split"] += 1
            return None
        test = best[0]
        gain = float(_information_gain(y, mask, self.classes_))
        bits = test_bits(test, X.shape[1], len(y)) + 0.5 * (len(np.unique(y)) - 1) * np.log2(len(y))
        if gain < float(self.min_gain) or len(y) * gain <= bits:
            a["rejected_mdl"] += 1
            return None
        real = test.evaluate(node.real_X)
        p_true, children = float(mask.mean()), []
        for i, (side, share) in enumerate(((False, 1.0 - p_true), (True, p_true))):
            rows, inside = real == side, mask == side
            constraints = node.constraints.copy()
            constraints.add(test, side)
            dist = self._distribution(y[inside])                                  # reais e consultas: ambos com o rótulo do Oracle
            seed = (node.real_X[rows], node.real_y[rows]) if rows.any() else (X[inside], y[inside])       # como no Original
            child = _Node(*seed, node.depth + 1, constraints, node.reach * share, dist, self.classes_[int(np.argmax(dist))],
                          parent_model=local_model, node_id=next_id + i)
            child.fidelity = self._fidelity(y[inside], child.prediction)
            child.stop_reason = StopReason.MAX_NODES
            children.append(child)
        fresh = self._fresh(node, self._v5_options.refine_accept_queries)
        if fresh is None:
            a["rejected_validation"] += 1
            return None
        Q, t = fresh
        after = np.where(test.evaluate(Q), self._label(children[1]), self._label(children[0]))
        low = lower_bound_of_improvement(t != self._label(node), t != after)
        if low <= 0:
            a["rejected_validation"] += 1
            return None
        a["expansions"].append({"node_id": int(node.node_id), "depth": int(node.depth), "lower95": low, "gain_bits": len(y) * gain, "bits": float(bits)})
        node.test, node.false_child, node.true_child = test, children[0], children[1]
        node.stop_reason, node.stop_detail = None, {}
        return children[0], children[1]


# -------------------------------------------------------------------- folhas suaves multiclasse
def fit_shrunk(X: np.ndarray, P: np.ndarray, parent: _Linear, strength: float) -> _Linear:
    """Multinomial nas variáveis e escalas do pai, com penalização ``strength·‖W − W_pai‖²`` (intercepto incluído)."""
    A = np.column_stack([np.ones(len(X)), (X[:, list(parent.feats)] - parent.mu) / parent.sd])
    shape, n = parent.W.shape, len(X)

    def f(w):
        W = w.reshape(shape)
        Q = _softmax_ref(A @ W)
        D = W - parent.W
        return (-(P * np.log(np.clip(Q, _EPS, 1.0))).sum() / n + strength * float((D * D).sum()),
                (A.T @ (Q[:, :-1] - P[:, :-1]) / n + 2.0 * strength * D).ravel())

    W = minimize(f, parent.W.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x.reshape(shape)
    return _Linear(parent.feats, parent.mu, parent.sd, W)


class SparseLeafV5(SparseLeafV2):
    """Folhas v2 e, em multiclasse, folhas encolhidas onde a v2 recusa por falta de linhas reais."""

    def _post(self, rows_of, at, guard: bool) -> None:
        super()._post(rows_of, at, guard)
        a = self.audit_
        a.update(shrunk_tried=0, shrunk_accepted=0)
        if len(self.classes_) <= 2:
            return
        parent_of = {c.node_id: node for node, _, _ in rows_of.values() if not node.is_leaf for c in (node.true_child, node.false_child)}
        back = {c: j for j, c in enumerate(self.classes_.tolist())}
        current = None
        for i in sorted(i for i, t in self.terminal_.items() if t["kind"] == "base"):
            node, idx, ridx = rows_of[i]
            if i not in parent_of or self._supported(ridx):
                continue
            a["shrunk_tried"] += 1
            if current is None:
                current = np.asarray([back[c] for c in self.predict(self._X[at]).tolist()])
            found = self._shrunk(node, idx, ridx, rows_of[parent_of[i].node_id][1])
            if found is None:
                continue
            choice, oof = found
            place = {int(p): q for q, p in enumerate(idx)}
            trial = current.copy()
            trial[ridx] = oof[[place[int(p)] for p in at[ridx]]]
            if np.mean(trial == self._yr) < np.mean(current == self._yr) - 1e-12 or \
                    balanced_accuracy(self._yr, trial) < balanced_accuracy(self._yr, current) - 1e-12:
                continue
            self.terminal_[i] = {"kind": "linear", "choice": choice}
            current = trial
            a["shrunk_accepted"] += 1

    def _shrunk(self, node, idx, ridx, pidx) -> Optional[tuple]:
        """(folha, classe prevista fora da dobra por linha de ``idx``) ou ``None``. As dobras ficam fora também do ajuste do pai."""
        cls = self._k_eff(self._P[pidx])
        n, best = len(idx), None
        if len(cls) < 2 or n < 2 * self.n_folds:
            return None
        norm = lambda rows: (lambda P: P / np.clip(P.sum(axis=1, keepdims=True), _EPS, None))(self._P[np.ix_(rows, cls)])
        P, target = norm(idx), self._P[idx].argmax(axis=1)
        for k in range(1, self.k_max + 1):
            npar = (len(cls) - 1) * (k + 1)
            if len(ridx) < self.min_real_rows_per_class * (k + 1) or len(pidx) < self.min_rows_per_param * npar:
                continue
            proba, complete = {s: np.zeros_like(P) for s in SHRINK}, True
            for va in _folds(n, self.n_folds):
                tr, rows = np.setdiff1d(np.arange(n), va, assume_unique=True), np.setdiff1d(pidx, idx[va], assume_unique=True)
                Pp = norm(rows)
                feats = self._select(self._X[rows], Pp).get(k)
                if feats is None:
                    complete = False
                    break
                parent = _fit_linear(self._X[rows], Pp, feats, self.ridge)
                for s in SHRINK:
                    proba[s][va] = fit_shrunk(self._X[idx[tr]], P[tr], parent, s).proba(self._X[idx[va]])
            for s in SHRINK if complete else ():
                bits = 0.5 * k * np.log2(n) + _ce_bits(P, proba[s])
                if best is None or bits < best[0]:
                    best = bits, k, s, proba[s]
        if best is None:
            return None
        _, k, s, Q = best
        logq = np.log(np.clip(Q, _EPS, 1.0))
        scaled = {t: np.exp(t * logq) / np.exp(t * logq).sum(axis=1, keepdims=True) for t in TEMPERATURES}
        temperature = min(TEMPERATURES, key=lambda t: (_ce_bits(P, scaled[t]), abs(np.log(t))))
        constant = np.zeros(len(self.classes_))
        constant[[int(np.flatnonzero(self.classes_ == c)[0]) for c in self.tree_.classes_]] = node.distribution
        oof = cls[Q.argmax(axis=1)]
        if np.mean(oof == target) < np.mean(target == constant.argmax()) or \
                _ce_bits(P, scaled[temperature]) >= _ce_bits(P, np.tile(np.clip(P.mean(axis=0), _EPS, 1.0), (n, 1))):
            return None                                                           # nem a concordância nem as probabilidades podem piorar
        Pp = norm(pidx)
        feats = self._select(self._X[pidx], Pp).get(k)
        if feats is None:
            return None
        parent = _fit_linear(self._X[pidx], Pp, feats, self.ridge)
        lin = fit_shrunk(self._X[idx], P, parent, s)
        lin.W = lin.W * temperature
        npar = (len(cls) - 1) * (k + 1)
        return LeafChoice("linear", float(best[0]), n, len(cls), npar, cls, linear=lin), oof


class V5SoftLeafMixin:
    """Troca ``SparseLeafV2`` por ``SparseLeafV5`` no fim do ajuste."""

    def fit(self, X, y=None, *, oracle=None, **kwargs):
        self.__dict__.pop("sparse_leaf_", None)
        super(SparseLeafV2Mixin, self).fit(X, y=y, oracle=oracle, **kwargs)
        o = self._v4_options
        self.sparse_leaf_ = SparseLeafV5(min_class_support=o.leaf_min_class_support, prior_correction=o.leaf_prior_correction,
                                         guard_ratio=o.leaf_guard_ratio).fit(self, oracle)
        return self


__all__ = ["RefinementMixin", "SparseLeafV5", "V5SoftLeafMixin", "fit_shrunk", "lower_bound_of_improvement", "refined_budget"]
