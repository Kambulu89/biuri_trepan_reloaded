"""4 (v4): ``SparseLeafMDL`` v2 — folhas lineares esparsas com três correções (docs/v4_nextgen/PREREGISTO_V4_42.md §2.1). Trilha AS, NÃO ontológica.

Parte da v1 (``core/sparse_leaf_mdl.py``, que não se altera): os mesmos dados, o mesmo ajuste e a mesma escolha por MDL. Muda só:

* **K_efetivo:** em multiclasse, o suporte real exigido é ``max(30, 10·K_ef)``, com ``K_ef`` = classes com ≥ ``min_class_support`` linhas reais no nó
  (a v1 usa o nº global de classes). O limiar nunca é mais exigente do que o da v1.
* **Correção de prior:** o ajuste suave acerta nas probabilidades, mas o argmax pode quase nunca escolher uma classe minoritária. Um
  deslocamento só dos interceptos aproxima a frequência das decisões da folha à do oráculo; só fica se a concordância FORA DA DOBRA subir.
* **Guarda em desequilíbrio (≥ ``guard_ratio``):** em vez de desligar tudo (E5 da v1), cada folha linear só fica se, com previsões fora da dobra nas
  linhas reais, nem a balanced accuracy nem a concordância descerem face à árvore base.

A referência é sempre a classe prevista pelo ORÁCULO; rótulos reais nunca entram. Nenhum parâmetro depende da identidade dos dados.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from core.oracle_cache import CachedOracle
from core.sparse_leaf_mdl import _EPS, SparseLeafMDL, _fit_linear, _folds, _log2
from core.v4.oblique_splits import literal_features

OFFSET_STEPS = 50


def test_bits(test, n_features: int, n: int) -> float:
    """L(teste) da v1; um literal oblíquo de k variáveis paga as k variáveis e k − 1 pesos."""
    bits = 1 + _log2(len(test.literals))
    for lit in test.literals:
        k = len(literal_features(lit))
        bits += k * _log2(n_features) + (k - 1) * 0.5 * _log2(n) + _log2(n) + 1
    return float(bits)


test_bits.__test__ = False


def decision_offset(proba: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Deslocamento por classe (em log-probabilidade) que iguala a frequência das decisões à de ``target`` (índices de coluna).

    Iteração multiplicativa de passo fixo; devolve o deslocamento de maior concordância (zero incluído; empate: o primeiro)."""
    K = proba.shape[1]
    L = np.log(np.clip(proba, _EPS, 1.0))
    want = np.bincount(target, minlength=K) + 1.0
    b, best = np.zeros(K), np.zeros(K)
    top = int((L.argmax(axis=1) == target).sum())
    for _ in range(OFFSET_STEPS):
        got = np.bincount((L + b).argmax(axis=1), minlength=K) + 1.0
        step = 0.5 * np.log(want / got)
        if not np.any(step):
            break
        b = b + step - step[-1]
        hit = int(((L + b).argmax(axis=1) == target).sum())
        if hit > top:
            top, best = hit, b.copy()
    return best


def balanced_accuracy(reference: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([np.mean(predicted[reference == c] == c) for c in np.unique(reference)]))


class SparseLeafV2(SparseLeafMDL):
    """Mesma interface da v1: ``fit(tree, oracle)`` e ``predict(X)``."""

    def __init__(self, min_class_support: int = 5, prior_correction: bool = True, guard_ratio: float = 3.0, **kw):
        super().__init__(**dict(dict(min_real_rows_floor=30, min_real_rows_per_class=10, prune_to_constant=False), **kw))
        if int(min_class_support) < 1 or not float(guard_ratio) >= 1.0:
            raise ValueError("min_class_support e guard_ratio têm de ser ≥ 1.")
        self.min_class_support, self.prior_correction, self.guard_ratio = int(min_class_support), bool(prior_correction), float(guard_ratio)

    def _k_eff(self, P):
        idx = np.asarray([j for j in super()._k_eff(P) if self._known[j]], dtype=int)      # só classes que a árvore conhece
        return idx if len(idx) else np.asarray([int(np.argmax(np.where(self._known, P.mean(axis=0), -1.0)))])

    # ------------------------------------------------------------------ suporte
    def effective_classes(self, ridx) -> int:
        return int((np.bincount(self._yr[ridx], minlength=len(self.classes_)) >= self.min_class_support).sum())

    def _supported(self, ridx) -> bool:
        if len(self.classes_) <= 2:
            return True                                                                    # binário: sem requisito, como na v1
        return len(ridx) >= max(self.min_real_rows_floor, self.min_real_rows_per_class * self.effective_classes(ridx))

    # ------------------------------------------------------------------ correções
    def _cross_fit(self, idx, choice):
        """(probabilidades fora da dobra, idem com o deslocamento aprendido nas outras dobras), nas classes efetivas da folha."""
        X, P = self._X[idx], self._P[np.ix_(idx, choice.classes_idx)]
        P = P / np.clip(P.sum(axis=1, keepdims=True), _EPS, None)
        target, k = P.argmax(axis=1), len(choice.linear.feats)
        plain, shifted = np.zeros_like(P), np.zeros_like(P)
        for va in _folds(len(X), self.n_folds):
            tr = np.setdiff1d(np.arange(len(X)), va, assume_unique=True)
            feats = self._select(X[tr], P[tr]).get(k)
            if feats is None:
                return None
            lin = _fit_linear(X[tr], P[tr], feats, self.ridge)
            plain[va] = lin.proba(X[va])
            use = self._offset_rows(idx[tr])
            shifted[va] = np.exp(np.log(np.clip(plain[va], _EPS, 1.0)) + decision_offset(lin.proba(X[tr][use]), target[tr][use]))
        return plain, shifted, target

    def _offset_rows(self, idx) -> np.ndarray:
        """Linhas reais do nó se forem ≥ ao mínimo de suporte; senão, todas (reais + consultas)."""
        real = self._is_real[idx]
        return real if real.sum() >= self.min_real_rows_floor else np.ones(len(idx), dtype=bool)

    def _correct_prior(self, idx, choice, cf) -> bool:
        plain, shifted, target = cf
        rows = self._offset_rows(idx)
        if (shifted[rows].argmax(axis=1) == target[rows]).sum() <= (plain[rows].argmax(axis=1) == target[rows]).sum():
            return False
        b = decision_offset(choice.linear.proba(self._X[idx][rows]), target[rows])
        if not np.any(b):
            return False
        choice.linear.W[0, :] += b[:-1] - b[-1]
        return True

    # ------------------------------------------------------------------ árvore
    def fit(self, tree, oracle) -> "SparseLeafV2":
        if oracle is None or not hasattr(oracle, "predict_proba"):
            raise ValueError("SparseLeafV2 precisa de um oráculo com predict_proba.")
        self.cached_oracle_ = CachedOracle(oracle)
        X = self._pool(tree)
        P = np.asarray(self.cached_oracle_.predict_proba(X), dtype=float)
        ocls = getattr(oracle, "classes_", None)
        self.classes_ = np.asarray(ocls) if ocls is not None else np.arange(P.shape[1])
        if P.shape != (len(X), len(self.classes_)):
            raise ValueError("predict_proba do oráculo com forma incompatível com classes_.")
        self.tree_, self.n_features_ = tree, X.shape[1]
        self._known = np.isin(self.classes_, tree.classes_)
        Xr = np.ascontiguousarray(tree.root_.real_X, dtype=np.float64)
        where = {X[i].tobytes(): i for i in range(len(X))}
        at = np.asarray([where[r.tobytes()] for r in Xr], dtype=int)                        # linha real → linha do conjunto
        self._X, self._P, self._yr = X, P, P[at].argmax(axis=1)
        self._is_real = np.zeros(len(X), dtype=bool)
        self._is_real[at] = True
        ratio = self.oracle_imbalance_ratio(X, P, Xr)
        self.terminal_: Dict[int, Dict[str, Any]] = {}
        self._cost: Dict[int, float] = {}
        rows_of: Dict[int, tuple] = {}
        a = self.audit_ = {"version": "v2", "pool_rows": int(len(X)), "real_rows": int(len(Xr)), "leaves_linear": 0, "nodes_pruned": 0,
                           "constant_prunes_blocked": 0, "min_real_rows": int(self.min_real_rows(len(self.classes_))),
                           "linear_blocked_by_support": 0, "imbalance_ratio_oracle_train": float(ratio), "linear_disabled_by_imbalance": False,
                           "guard_active": bool(ratio >= self.guard_ratio), "guard_rejected": 0, "prior_corrected": 0, "leaf_decisions": [],
                           "uses_real_labels": False}

        def choose(idx, ridx):
            ok = self._supported(ridx)
            a["linear_blocked_by_support"] += not ok
            return self._leaf(X[idx], P[idx], allow_linear=ok)

        def rec(node, idx, ridx) -> bool:
            rows_of[node.node_id] = (node, idx, ridx)
            if node.is_leaf:
                ch = choose(idx, ridx) if len(idx) else None
                self.terminal_[node.node_id] = {"kind": "linear" if ch is not None and ch.kind == "linear" else "base", "choice": ch}
                self._cost[node.node_id] = ch.mdl_bits if ch is not None else 0.0
                return True
            m, mr = node.test.evaluate(X[idx]), node.test.evaluate(Xr[ridx])
            both = [rec(node.true_child, idx[m], ridx[mr]), rec(node.false_child, idx[~m], ridx[~mr])]
            sub = self._cost[node.true_child.node_id] + self._cost[node.false_child.node_id] + test_bits(node.test, self.n_features_, len(idx))
            self._cost[node.node_id] = sub
            if not (self.prune and all(both) and len(idx)):
                return False
            ch = choose(idx, ridx)
            if ch.mdl_bits > sub:
                return False
            if ch.kind != "linear":
                a["constant_prunes_blocked"] += 1
                return False
            for c in (node.true_child, node.false_child):
                self.terminal_.pop(c.node_id, None)
            self.terminal_[node.node_id] = {"kind": "linear", "choice": ch}
            a["nodes_pruned"] += 1
            self._cost[node.node_id] = ch.mdl_bits
            return True

        rec(tree.root_, np.arange(len(X)), np.arange(len(Xr)))
        self._post(rows_of, at, a["guard_active"])
        for i, t in sorted(self.terminal_.items()):
            _, idx, ridx = rows_of[i]
            a["leaf_decisions"].append({"node_id": int(i), "n": int(len(idx)), "n_real": int(len(ridx)), "kind": t["kind"],
                                        "k_eff": self.effective_classes(ridx), "n_params": t["choice"].n_params if t["choice"] else 0})
        a["leaves_linear"] = sum(t["kind"] == "linear" for t in self.terminal_.values())
        a["oracle_cache"] = self.cached_oracle_.summary()
        a.update(self.complexity())
        for name in ("_X", "_P", "_yr", "_is_real", "_known", "_cost"):
            self.__dict__.pop(name)
        return self

    def _post(self, rows_of, at, guard: bool) -> None:
        """Correção de prior e, em desequilíbrio, guarda (por ordem de nó; cada decisão conta com as anteriores)."""
        linear: List[int] = sorted(i for i, t in self.terminal_.items() if t["kind"] == "linear")
        if not linear or not (guard or self.prior_correction):
            return
        current = None
        if guard:
            back = {c: j for j, c in enumerate(self.classes_.tolist())}
            current = np.asarray([back[c] for c in self.tree_._predict_with_root(self.tree_.root_, self._X[at]).tolist()])
        for i in linear:
            node, idx, ridx = rows_of[i]
            choice = self.terminal_[i]["choice"]
            cf = self._cross_fit(idx, choice)
            fixed = bool(self.prior_correction and cf is not None and self._correct_prior(idx, choice, cf))
            if guard:
                accept = cf is not None
                if accept:
                    proba = cf[1] if fixed else cf[0]
                    place = {int(p): q for q, p in enumerate(idx)}
                    trial = current.copy()
                    trial[ridx] = choice.classes_idx[proba[[place[int(p)] for p in at[ridx]]].argmax(axis=1)] if len(ridx) else trial[ridx]
                    accept = balanced_accuracy(self._yr, trial) >= balanced_accuracy(self._yr, current) - 1e-12 and \
                        np.mean(trial == self._yr) >= np.mean(current == self._yr) - 1e-12
                if not accept:
                    self.audit_["guard_rejected"] += 1
                    self._restore(node)
                    continue
                current = trial
            self.audit_["prior_corrected"] += fixed

    def _restore(self, node) -> None:
        """Repõe a subárvore base por baixo de ``node``."""
        self.terminal_.pop(node.node_id, None)
        stack = [node]
        while stack:
            n = stack.pop()
            if n.is_leaf:
                self.terminal_[n.node_id] = {"kind": "base", "choice": None}
            else:
                stack += [n.true_child, n.false_child]

    def predict_proba(self, X) -> np.ndarray:
        """Nas classes da árvore; coerente com ``predict``."""
        X = np.asarray(X, dtype=float)
        col = {c: j for j, c in enumerate(self.tree_.classes_.tolist())}
        out = np.zeros((len(X), len(col)))
        for i in range(len(X)):
            row = X[i:i + 1]
            node = self._terminal_node(row)
            t = self.terminal_[node.node_id]
            if t["kind"] == "base":
                out[i] = node.distribution
            else:
                out[i, [col[c] for c in self.classes_[t["choice"].classes_idx].tolist()]] = t["choice"].linear.proba(row)[0]
        return out


class SparseLeafV2Mixin:
    """Ajusta as folhas depois da árvore (e da poda, se ligada); as previsões passam a ser as do invólucro."""

    def fit(self, X, y=None, *, oracle=None, **kwargs):
        self.__dict__.pop("sparse_leaf_", None)
        super().fit(X, y=y, oracle=oracle, **kwargs)
        o = self._v4_options
        self.sparse_leaf_ = SparseLeafV2(min_class_support=o.leaf_min_class_support, prior_correction=o.leaf_prior_correction,
                                         guard_ratio=o.leaf_guard_ratio).fit(self, oracle)
        return self

    def predict(self, X):
        leaf = self.__dict__.get("sparse_leaf_")
        return leaf.predict(X) if leaf is not None else super().predict(X)

    def predict_proba(self, X):
        leaf = self.__dict__.get("sparse_leaf_")
        return leaf.predict_proba(X) if leaf is not None else super().predict_proba(X)
