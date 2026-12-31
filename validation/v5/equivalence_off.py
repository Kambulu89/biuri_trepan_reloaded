"""Impressão digital da árvore v4 em dados sintéticos: consultas ao Oracle, estrutura e previsões, byte a byte.

Corre-se nesta árvore de código e na de ``aed49ca`` (``--root``); com ``core/v5`` presente usa ``v5_tree_class`` com as omissões. As saídas têm de ser iguais.
"""
import argparse
import hashlib
import importlib.util
import json
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.root)
    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from core.as_trepan_v4 import AS4Options, v4_tree_class
    from core.trepan_original import TrepanOriginalClassifier
    if importlib.util.find_spec("core.v5") is not None:
        from core.v5.options import v5_tree_class
        cls = v5_tree_class(TrepanOriginalClassifier)
    else:
        cls = v4_tree_class(TrepanOriginalClassifier, AS4Options(sampler="gmm", oblique="free", sparse_leaf="v2"))

    def walk(node):
        if node is None:
            return None
        d = vars(node)
        kids = [walk(d[k]) for k in sorted(d) if type(d[k]) is type(node) and k != "parent"]
        return [repr(d.get("test")), repr(d.get("prediction")), int(d["node_id"]), hashlib.sha256(np.asarray(d["real_X"]).tobytes()).hexdigest(), kids]

    class Logged:
        def __init__(self, model):
            self.model, self.h, self.rows = model, hashlib.sha256(), 0
            self.classes_ = model.classes_

        def _log(self, X):
            X = np.ascontiguousarray(X, dtype=float)
            self.h.update(X.tobytes())
            self.rows += len(X)
            return X

        def predict(self, X):
            return self.model.predict(self._log(X))

        def predict_proba(self, X):
            return self.model.predict_proba(self._log(X))

    out = {}
    for name, seed in [(n, s) for n in ("continuous", "binary", "mixed", "multiclass") for s in (7, 42)]:
        rng = np.random.default_rng(seed)
        C, B = rng.standard_normal((400, 4)), (rng.random((400, 5)) < 0.4).astype(float)
        X = {"continuous": C, "binary": B, "mixed": np.hstack([C, B]), "multiclass": np.hstack([C, B])}[name]
        score = X[:, 0] + X[:, 1] * X[:, 2] - 0.5 * X[:, 3]
        y = np.digitize(score, np.quantile(score, (0.25, 0.5, 0.75) if name == "multiclass" else (0.5,)))
        oracle = Logged(MLPClassifier((8,), max_iter=200, random_state=seed).fit(X, y))
        tree = cls(max_nodes=11, random_state=seed).fit(X, oracle=oracle)
        T = rng.standard_normal((500, X.shape[1]))
        sha = lambda v: hashlib.sha256(v).hexdigest()
        out[f"{name}/{seed}"] = {"queries": oracle.h.hexdigest(), "query_rows": oracle.rows, "membership_queries": int(tree.membership_queries_),
                                 "tree": sha(json.dumps(walk(tree.root_)).encode()), "nodes": int(tree._count_nodes(tree.root_)),
                                 "pred": sha(np.asarray(tree.predict(T)).tobytes()), "proba": sha(np.asarray(tree.predict_proba(T), dtype=float).tobytes())}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
