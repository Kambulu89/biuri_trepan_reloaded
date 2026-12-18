"""v3.4-b (AS-TREPAN) — folhas lineares esparsas sob MDL, ajustadas SÓ às probabilidades do oráculo (pré-registo v3.4 §2.2).

Invólucro pós-ajuste de uma árvore TREPAN já treinada (Original ou Reloaded); não altera a árvore nem os ficheiros congelados.

* **Dados:** todas as linhas que a árvore guardou (linhas reais da raiz ∪ consultas de todos os nós), sem duplicados, encaminhadas até às folhas.
  **Alvo = ``predict_proba`` do oráculo**, pedido através de ``CachedOracle`` (as consultas contam no oráculo recebido, que no benchmark é o
  FrozenOracle dentro do âmbito do braço). Nunca recebe rótulos reais. Não sorteia pontos novos.
* **Classes efetivas por nó:** ``K_eff`` = classes com probabilidade média do oráculo ≥ ``min_class_prob`` nas linhas do nó; as restantes têm
  probabilidade 0 no modelo do nó. ``K_eff = 1`` ⇒ só folha constante.
* **Folha linear:** regressão logística multinomial com classe de referência ⇒ exatamente ``(K_eff − 1)·(k + 1)`` parâmetros livres (binário:
  ``k + 1``), ``k ∈ {1, …, k_max}`` variáveis padronizadas no nó, ajustada por entropia cruzada SUAVE às probabilidades do oráculo (L-BFGS;
  ridge ``ridge`` só nos coeficientes, para estabilidade). Esparsidade por cardinalidade escolhida por MDL (L0).
* **MDL (bits):** ``L(modelo) = n_par·½·log₂ n + k·log₂ d + 1``; ``L(dados|modelo)`` = entropia cruzada FORA DA DOBRA (``n_folds`` dobras
  determinísticas nas linhas do nó), em bits. Constante: ``n_par = K_eff − 1``, k = 0. Linear só se ``n ≥ min_rows_per_param·n_par`` e
  ``MDL < MDL constante``.
* **Suporte real mínimo em multiclasse (v3.4.1, desligado por omissão):** com ``min_real_rows_floor``/``min_real_rows_per_class`` definidos e
  ``K > 2`` classes no oráculo, uma folha/subárvore só pode receber modelo linear se o nó tiver ``≥ max(floor, per_class·K)`` linhas REAIS de
  treino (as consultas sintéticas não contam). Binário: sem alteração.
* **Poda MDL de baixo para cima:** um nó interno cujos filhos são terminais passa a terminal se a melhor folha nas suas linhas custa
  ``≤ Σ custo(filhos) + L(teste)``, ``L(teste) = 1 + log₂(n_lit) + Σ_lit (log₂ d + log₂ n + 1)``. Com ``prune_to_constant=False`` (emenda E4,
  v3.4.2) a subárvore só é substituída se a melhor folha for LINEAR; nunca por uma folha constante (a árvore base mantém os seus testes).
* **Desequilíbrio (E5, v3.4.3, desligado por omissão):** com ``disable_linear_if_imbalance = r*``, se a razão maioritária/minoritária das
  classes PREVISTAS pelo oráculo nas linhas reais de treino for ``≥ r*``, nenhuma folha fica linear e nada é podado (árvore base intacta).
  Calculada com as probabilidades já pedidas para o pool (sem consultas novas, sem rótulos reais). Abaixo de ``r*``: exatamente a v3.4.2.
* **Previsão:** folha linear ⇒ argmax do softmax nas classes efetivas; folha da árvore não alterada ⇒ a distribuição original da folha
  (sem aceitações, as previsões são as da árvore base); nó podado para constante ⇒ argmax da média das probabilidades do oráculo.

Dataset-agnóstico: só vê matrizes, probabilidades e a estrutura da árvore.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from core.oracle_cache import CachedOracle

_EPS = 1e-12


def _log2(x: float) -> float:
    return math.log2(max(float(x), 1.0))


def _ce_bits(P: np.ndarray, Q: np.ndarray) -> float:
    """Σ_i −Σ_c p_ic·log₂ q_ic (entropia cruzada total em bits)."""
    return float(-(P * np.log2(np.clip(Q, _EPS, 1.0))).sum())


def _folds(n: int, k: int) -> List[np.ndarray]:
    """Dobras determinísticas por posição (i mod k) — sem aleatoriedade, reprodutível."""
    idx = np.arange(n)
    return [idx[idx % k == j] for j in range(k)]


def _softmax_ref(Z: np.ndarray) -> np.ndarray:
    """Softmax com classe de referência (última, logit 0)."""
    full = np.concatenate([Z, np.zeros((Z.shape[0], 1))], axis=1)
    full -= full.max(axis=1, keepdims=True)
    E = np.exp(full)
    return E / E.sum(axis=1, keepdims=True)


@dataclass
class _Linear:
    feats: Tuple[int, ...]
    mu: np.ndarray
    sd: np.ndarray
    W: np.ndarray            # (k + 1) × (K_eff − 1); linha 0 = intercepto

    def proba(self, X: np.ndarray) -> np.ndarray:
        Z = (X[:, list(self.feats)] - self.mu) / self.sd
        A = np.column_stack([np.ones(len(Z)), Z])
        return _softmax_ref(A @ self.W)


def _fit_linear(X: np.ndarray, P: np.ndarray, feats: Tuple[int, ...], ridge: float) -> _Linear:
    Xs = X[:, list(feats)]
    mu = Xs.mean(axis=0)
    sd = Xs.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([np.ones(len(Xs)), (Xs - mu) / sd])
    n, p = A.shape
    km1 = P.shape[1] - 1
    mask = np.ones((p, km1)); mask[0, :] = 0.0                    # sem ridge no intercepto

    def f(w):
        W = w.reshape(p, km1)
        Q = _softmax_ref(A @ W)
        loss = -(P * np.log(np.clip(Q, _EPS, 1.0))).sum() / n + ridge * float((mask * W * W).sum())
        G = A.T @ (Q[:, :km1] - P[:, :km1]) / n + 2.0 * ridge * mask * W
        return loss, G.ravel()

    w0 = np.zeros(p * km1)
    prior = np.clip(P.mean(axis=0), _EPS, 1.0)
    w0.reshape(p, km1)[0, :] = np.log(prior[:km1] / prior[-1])
    res = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return _Linear(tuple(int(j) for j in feats), mu, sd, res.x.reshape(p, km1))


@dataclass
class LeafChoice:
    kind: str                       # "constant" | "linear"
    mdl_bits: float
    n_rows: int
    k_eff: int
    n_params: int
    classes_idx: np.ndarray         # índices (no espaço de classes do oráculo) das classes efetivas
    const_q: Optional[np.ndarray] = None
    linear: Optional[_Linear] = None
    mdl_constant: float = float("nan")
    mdl_linear: Dict[int, float] = field(default_factory=dict)


def linear_leaf_equations(choice: "LeafChoice", feature_names, class_labels) -> Dict[str, Any]:
    """Equações EXATAS de uma folha linear nas unidades ORIGINAIS das features (só leitura; nada é reajustado).

    Softmax com classe de referência ``r`` (a última classe efetiva, logit 0): para cada outra classe ``c``,
    ``logit_c(x) = b_c + Σ_j a_cj·x_j`` com ``a_cj = W[j, c] / sd_j`` e ``b_c = W[0, c] − Σ_j W[j, c]·mu_j / sd_j``;
    ``P(c | x) = exp(logit_c) / (1 + Σ_c' exp(logit_c'))`` e ``P(r | x) = 1 / (1 + Σ_c' exp(logit_c'))``. Previsão = argmax."""
    lin = choice.linear
    if lin is None:
        raise ValueError("a folha não é linear.")
    names = [str(n) for n in feature_names]
    labels = [str(class_labels[int(i)]) if int(i) < len(class_labels) else str(int(i)) for i in choice.classes_idx]
    feats = [names[j] if j < len(names) else f"x{j}" for j in lin.feats]
    ref = labels[-1]
    logits = []
    for c in range(lin.W.shape[1]):
        a = [float(lin.W[1 + k, c] / lin.sd[k]) for k in range(len(feats))]
        b = float(lin.W[0, c] - sum(lin.W[1 + k, c] * lin.mu[k] / lin.sd[k] for k in range(len(feats))))
        terms = " ".join(f"{'+' if v >= 0 else '−'} {abs(v):.4g}·{f}" for v, f in zip(a, feats))
        logits.append({"class": labels[c], "intercept": b, "coefficients": dict(zip(feats, a)),
                       "text": f"logit({labels[c]} vs {ref}) = {b:.4g} {terms}".strip()})
    return {"reference_class": ref, "classes": labels, "features": feats, "n_params": int(choice.n_params), "logits": logits,
            "rule": "P(c|x) = exp(logit_c) / (1 + Σ exp(logit)); P(referência|x) = 1 / (1 + Σ exp(logit)); prevê-se a classe de maior P."}


class SparseLeafMDL:
    """Invólucro AS-TREPAN: ``SparseLeafMDL(...).fit(tree, oracle)`` e depois ``predict(X)``."""

    def __init__(self, k_max: int = 2, screen: int = 8, n_folds: int = 3, min_class_prob: float = 0.01,
                 min_rows_per_param: int = 10, ridge: float = 1e-4, prune: bool = True,
                 min_real_rows_floor: Optional[int] = None, min_real_rows_per_class: Optional[int] = None,
                 prune_to_constant: bool = True, disable_linear_if_imbalance: Optional[float] = None):
        if not (1 <= int(k_max) <= 2):
            raise ValueError("k_max ∈ {1, 2} (pré-registo v3.4).")
        if int(n_folds) < 2 or int(screen) < int(k_max) or not (0.0 <= float(min_class_prob) < 1.0):
            raise ValueError("configuração inválida do SparseLeafMDL.")
        self.k_max, self.screen, self.n_folds = int(k_max), int(screen), int(n_folds)
        self.min_class_prob, self.min_rows_per_param = float(min_class_prob), int(min_rows_per_param)
        self.ridge, self.prune = float(ridge), bool(prune)
        if (min_real_rows_floor is None) != (min_real_rows_per_class is None):
            raise ValueError("min_real_rows_floor e min_real_rows_per_class definem-se em conjunto.")
        self.min_real_rows_floor = None if min_real_rows_floor is None else int(min_real_rows_floor)
        self.min_real_rows_per_class = None if min_real_rows_per_class is None else int(min_real_rows_per_class)
        self.prune_to_constant = bool(prune_to_constant)
        if disable_linear_if_imbalance is not None and not float(disable_linear_if_imbalance) >= 1.0:
            raise ValueError("disable_linear_if_imbalance tem de ser None ou ≥ 1.")
        self.disable_linear_if_imbalance = None if disable_linear_if_imbalance is None else float(disable_linear_if_imbalance)

    @staticmethod
    def oracle_imbalance_ratio(X_pool: np.ndarray, P_pool: np.ndarray, X_real: np.ndarray) -> float:
        """E5 (v3.4.3): razão maioritária/minoritária das classes PREVISTAS pelo oráculo (argmax) nas linhas reais de treino, contadas tal como
        aparecem. Usa só as probabilidades já pedidas para o pool (as linhas reais fazem parte dele): nenhuma consulta nova, nenhum rótulo real.
        Só contam as classes previstas ≥ 1 vez; uma única classe prevista ⇒ 1."""
        if len(X_real) == 0:
            return 1.0
        Xp = np.ascontiguousarray(X_pool, dtype=np.float64)
        index = {Xp[i].tobytes(): i for i in range(len(Xp))}
        Xr = np.ascontiguousarray(X_real, dtype=np.float64)
        rows = np.fromiter((index[Xr[i].tobytes()] for i in range(len(Xr))), dtype=int, count=len(Xr))
        counts = np.bincount(np.argmax(P_pool[rows], axis=1), minlength=P_pool.shape[1])
        present = counts[counts > 0]
        return float(present.max() / present.min()) if len(present) >= 2 else 1.0

    # ------------------------------------------------------------------ dados
    @staticmethod
    def _pool(tree) -> np.ndarray:
        d = int(tree.root_.real_X.shape[1])
        parts = [np.asarray(tree.root_.real_X, dtype=float)]
        for node in tree.iter_nodes():
            q = np.asarray(node.query_X, dtype=float)
            if q.ndim == 2 and q.shape[0] and q.shape[1] == d:
                parts.append(q)
        X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)
        _, first = np.unique(X.view(np.dtype((np.void, X.dtype.itemsize * d))).ravel(), return_index=True)
        return X[np.sort(first)]

    # ------------------------------------------------------------------ folha
    def _k_eff(self, P: np.ndarray) -> np.ndarray:
        m = P.mean(axis=0)
        idx = np.flatnonzero(m >= self.min_class_prob)
        return idx if len(idx) else np.asarray([int(np.argmax(m))])

    def _screen(self, X: np.ndarray, P: np.ndarray) -> List[int]:
        Xc = X - X.mean(axis=0)
        Pc = P - P.mean(axis=0)
        sx = np.sqrt((Xc ** 2).sum(axis=0))
        sp = np.sqrt((Pc ** 2).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.abs(Xc.T @ Pc) / np.outer(sx, sp)
        C = np.nan_to_num(C, nan=0.0)
        score = C.max(axis=1)
        score[sx <= 0] = -1.0
        order = np.argsort(-score, kind="stable")
        return [int(j) for j in order[: self.screen] if score[j] > 0]

    def _select(self, X: np.ndarray, P: np.ndarray) -> Dict[int, Tuple[int, ...]]:
        """Seleção gulosa nas linhas de AJUSTE: k = 1 a melhor; k = 2 acrescenta a melhor segunda (perda in-sample)."""
        cand = self._screen(X, P)
        out: Dict[int, Tuple[int, ...]] = {}
        if not cand:
            return out
        def loss(feats):
            lin = _fit_linear(X, P, feats, self.ridge)
            return _ce_bits(P, lin.proba(X))
        best = min(cand, key=lambda j: (loss((j,)), j))
        out[1] = (best,)
        if self.k_max >= 2 and len(cand) > 1:
            second = min((j for j in cand if j != best), key=lambda j: (loss((best, j)), j))
            out[2] = (best, second)
        return out

    def min_real_rows(self, n_classes: int) -> int:
        """Linhas reais mínimas para um modelo linear (0 = sem requisito: regra desligada ou problema binário)."""
        if self.min_real_rows_floor is None or int(n_classes) <= 2:
            return 0
        return max(self.min_real_rows_floor, self.min_real_rows_per_class * int(n_classes))

    def _leaf(self, X: np.ndarray, Pfull: np.ndarray, allow_linear: bool = True) -> LeafChoice:
        n, d = X.shape
        cls = self._k_eff(Pfull)
        P = Pfull[:, cls]
        P = P / np.clip(P.sum(axis=1, keepdims=True), _EPS, None)
        K = len(cls)
        npar_c = K - 1
        if n < self.n_folds * 2 or K == 1 or not allow_linear:
            q = np.clip(P.mean(axis=0), _EPS, 1.0); q = q / q.sum()
            bits = npar_c * 0.5 * _log2(n) + 1 + _ce_bits(P, np.tile(q, (n, 1)))
            return LeafChoice("constant", bits, n, K, npar_c, cls, const_q=q, mdl_constant=bits)
        folds = _folds(n, self.n_folds)
        ce_c = 0.0
        ce_l: Dict[int, float] = {}
        seen_k: Dict[int, int] = {}
        for va in folds:
            tr = np.setdiff1d(np.arange(n), va, assume_unique=True)
            q = np.clip(P[tr].mean(axis=0), _EPS, 1.0); q = q / q.sum()
            ce_c += _ce_bits(P[va], np.tile(q, (len(va), 1)))
            for k, feats in self._select(X[tr], P[tr]).items():
                lin = _fit_linear(X[tr], P[tr], feats, self.ridge)
                ce_l[k] = ce_l.get(k, 0.0) + _ce_bits(P[va], lin.proba(X[va]))
                seen_k[k] = seen_k.get(k, 0) + 1
        mdl_c = npar_c * 0.5 * _log2(n) + 1 + ce_c
        q_all = np.clip(P.mean(axis=0), _EPS, 1.0); q_all = q_all / q_all.sum()
        best = LeafChoice("constant", mdl_c, n, K, npar_c, cls, const_q=q_all, mdl_constant=mdl_c)
        mdl_l: Dict[int, float] = {}
        for k, ce in sorted(ce_l.items()):
            if seen_k.get(k, 0) != len(folds):            # o custo fora da dobra tem de cobrir TODAS as linhas
                continue
            npar = (K - 1) * (k + 1)
            if n < self.min_rows_per_param * npar:
                continue
            mdl_l[k] = npar * 0.5 * _log2(n) + k * _log2(d) + 1 + ce
        best.mdl_linear = dict(mdl_l)
        if mdl_l:
            k_best = min(mdl_l, key=lambda k: (mdl_l[k], k))
            if mdl_l[k_best] < mdl_c:
                feats = self._select(X, P).get(k_best)
                if feats is not None:
                    lin = _fit_linear(X, P, feats, self.ridge)
                    best = LeafChoice("linear", mdl_l[k_best], n, K, (K - 1) * (k_best + 1), cls, linear=lin,
                                      mdl_constant=mdl_c, mdl_linear=dict(mdl_l))
        return best

    # ------------------------------------------------------------------ árvore
    def fit(self, tree, oracle) -> "SparseLeafMDL":
        if oracle is None or not hasattr(oracle, "predict_proba"):
            raise ValueError("SparseLeafMDL precisa de um oráculo com predict_proba (alvo = probabilidades do oráculo).")
        self.cached_oracle_ = CachedOracle(oracle)
        X = self._pool(tree)
        P = np.asarray(self.cached_oracle_.predict_proba(X), dtype=float)
        ocls = getattr(oracle, "classes_", None)
        self.classes_ = np.asarray(ocls) if ocls is not None else np.arange(P.shape[1])
        if P.shape != (len(X), len(self.classes_)):
            raise ValueError("predict_proba do oráculo com forma incompatível com classes_.")
        self.tree_ = tree
        self.n_features_ = X.shape[1]
        self.terminal_: Dict[int, Dict[str, Any]] = {}      # node_id -> {"kind": base|constant|linear, ...}
        Xr = np.asarray(tree.root_.real_X, dtype=float)
        min_real = self.min_real_rows(len(self.classes_))
        ratio = self.oracle_imbalance_ratio(X, P, Xr)
        disabled = self.disable_linear_if_imbalance is not None and ratio >= self.disable_linear_if_imbalance
        self.audit_: Dict[str, Any] = {"pool_rows": int(len(X)), "real_rows": int(len(Xr)), "leaves_linear": 0, "nodes_pruned": 0, "constant_prunes_blocked": 0,
                                       "min_real_rows": int(min_real), "linear_blocked_by_support": 0, "leaf_decisions": [],
                                       "imbalance_ratio_oracle_train": float(ratio), "linear_disabled_by_imbalance": bool(disabled)}
        self._cost: Dict[int, float] = {}
        prune = self.prune and not disabled            # E5: sem lineares nem poda ⇒ a árvore base fica intacta

        def leaf(idx, ridx) -> LeafChoice:
            if disabled:
                return self._leaf(X[idx], P[idx], allow_linear=False)
            ok = len(ridx) >= min_real
            if not ok:
                self.audit_["linear_blocked_by_support"] += 1
            return self._leaf(X[idx], P[idx], allow_linear=ok)

        def rec(node, idx, ridx) -> bool:
            """Devolve True se o nó fica terminal (``idx`` = linhas do pool; ``ridx`` = linhas reais de treino)."""
            if node.is_leaf:
                ch = leaf(idx, ridx) if len(idx) else None
                if ch is not None and ch.kind == "linear":
                    self.terminal_[node.node_id] = {"kind": "linear", "choice": ch}
                    self.audit_["leaves_linear"] += 1
                else:
                    self.terminal_[node.node_id] = {"kind": "base", "choice": ch}
                self._cost[node.node_id] = ch.mdl_bits if ch is not None else 0.0
                self.audit_["leaf_decisions"].append({"node_id": int(node.node_id), "n": int(len(idx)), "n_real": int(len(ridx)),
                                                      "kind": self.terminal_[node.node_id]["kind"],
                                                      "k_eff": (ch.k_eff if ch else 0), "n_params": (ch.n_params if ch else 0)})
                return True
            m = node.test.evaluate(X[idx]) if len(idx) else np.zeros(0, dtype=bool)
            mr = node.test.evaluate(Xr[ridx]) if len(ridx) else np.zeros(0, dtype=bool)
            t_ok = rec(node.true_child, idx[m], ridx[mr])
            f_ok = rec(node.false_child, idx[~m], ridx[~mr])
            sub = self._cost[node.true_child.node_id] + self._cost[node.false_child.node_id] \
                + 1 + _log2(len(node.test.literals)) + sum(_log2(self.n_features_) + _log2(len(idx)) + 1 for _ in node.test.literals)
            self._cost[node.node_id] = sub
            if not (prune and t_ok and f_ok and len(idx)):
                return False
            ch = leaf(idx, ridx)
            if ch.mdl_bits <= sub and (ch.kind == "linear" or self.prune_to_constant):
                for c in (node.true_child, node.false_child):
                    if self.terminal_.get(c.node_id, {}).get("kind") == "linear":
                        self.audit_["leaves_linear"] -= 1
                    self.terminal_.pop(c.node_id, None)
                self.terminal_[node.node_id] = {"kind": ch.kind, "choice": ch}
                if ch.kind == "linear":
                    self.audit_["leaves_linear"] += 1
                self.audit_["nodes_pruned"] += 1
                self._cost[node.node_id] = ch.mdl_bits
                return True
            if ch.mdl_bits <= sub:                  # só chega aqui com prune_to_constant=False e melhor folha constante
                self.audit_["constant_prunes_blocked"] += 1
            return False

        rec(tree.root_, np.arange(len(X)), np.arange(len(Xr)))
        self.audit_["oracle_cache"] = self.cached_oracle_.summary()
        self.audit_.update(self.complexity())
        return self

    def _terminal_node(self, row: np.ndarray):
        node = self.tree_.root_
        while node.node_id not in self.terminal_:
            node = node.true_child if bool(node.test.evaluate(row)[0]) else node.false_child
        return node

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = []
        for i in range(len(X)):
            row = X[i:i + 1]
            node = self._terminal_node(row)
            t = self.terminal_[node.node_id]
            if t["kind"] == "base":
                out.append(self.tree_.classes_[int(np.argmax(node.distribution))])
            elif t["kind"] == "linear":
                ch = t["choice"]
                out.append(self.classes_[ch.classes_idx[int(np.argmax(ch.linear.proba(row)[0]))]])
            else:
                ch = t["choice"]
                out.append(self.classes_[ch.classes_idx[int(np.argmax(ch.const_q))]])
        return np.asarray(out)

    def complexity(self) -> Dict[str, int]:
        def walk(node, depth):
            if node.node_id in self.terminal_:
                return 1, depth, 1
            a = walk(node.true_child, depth + 1)
            b = walk(node.false_child, depth + 1)
            return 1 + a[0] + b[0], max(a[1], b[1]), a[2] + b[2]
        nodes, depth, leaves = walk(self.tree_.root_, int(self.tree_.root_.depth))
        lin = [t["choice"] for t in self.terminal_.values() if t["kind"] == "linear"]
        return {"ll_node_count": int(nodes), "ll_depth": int(depth), "ll_leaves": int(leaves), "ll_linear_leaves": len(lin),
                "ll_linear_params": int(sum(c.n_params for c in lin))}


__all__ = ["SparseLeafMDL", "LeafChoice"]
