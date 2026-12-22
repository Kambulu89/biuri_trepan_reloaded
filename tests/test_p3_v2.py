"""P3-v2: gerador, controlos e regras de decisão do pré-registo."""
import json

import numpy as np
import pytest

from validation.benchmark import eval_p3_v2 as E
from validation.benchmark import report_p3_v2 as RP


def test_grid_matches_the_preregistration():
    t = E.tasks()
    assert len(t) == len(set(t)) == 80 and {s for _, s in t} == set(range(5001, 5011)) and E.COST_SEED not in E.SEEDS


def test_runs_are_independent_and_evaluation_shares_only_the_population():
    X, y, n = E.make_data((400, 1, 2), 5001)
    X2, _, _ = E.make_data((400, 1, 3), 5001)
    assert n == 300 and X.shape == (5300, 40) and not np.allclose(X[:n], X2[:n])      # outra configuração, mesma seed ⇒ outros dados
    A, b, _ = E.make_data((400, 1, 2), 5001)
    assert np.array_equal(X, A) and np.array_equal(y, b)
    assert abs(E.make_data((400, 4, 3), 5002)[1][300:].tolist().count(0) / 5000 - 4 / 6) < 0.05


def test_permuted_controls_are_coherent_wrong_ontologies():
    from core.benchmark.semantic import chance_retention, column_groups
    X, _, n = E.make_data((400, 1, 2), 5001)
    ctx, audit = E.control_contexts((400, 1, 2), 5001, X[:n])
    Z = (X[:n] - X[:n].mean(0)) / X[:n].std(0)
    assert len({ctx[a].info["perm_hash"] for a in E.PERM_ARMS}) == E.N_PERM
    for a in E.PERM_ARMS:
        g, D = column_groups(ctx[a]), ctx[a].transform(X[:n])[:, 40:]
        assert audit[a]["retention"] <= chance_retention(g) + 1e-12 and audit[a]["n_derived"] == 8
        for k in range(8):                                                             # agregado = média das colunas do seu próprio grupo
            assert np.allclose(D[:, k], Z[:, [i for i in range(40) if g[i] == ctx[a].groups[40 + k]]].mean(1))
    assert audit["r_to"]["z"] > 2 > max(audit[a]["z"] for a in E.PERM_ARMS)


def _p(mean, half):
    m = np.array(mean, float)
    return {"mean": m, "lcb": m - half, "ucb": m + half, "supported": bool(np.all(m - half > 0))}


@pytest.mark.parametrize("mean,half,word", [((3, 3), 1, "1b e 3b"), ((3, 1.5), 1, "efeito pequeno"), ((3, 0.5), 1, "suspensas"), ((3, 1.5), 2, "INCONCLUSIVA")])
def test_consequences_follow_section_6(mean, half, word):
    assert word in RP.verdict(_p(mean, half))


def test_stratified_interval_weights_configurations_equally():
    p = RP.stratified({"a": np.array([[0.0, 0], [2, 2]]), "b": np.array([[4.0, 4], [6, 6], [5, 5], [5, 5]])})
    assert np.allclose(p["mean"], 3.0) and p["df"] == 4
    assert np.allclose(p["se"], np.sqrt(2 / 2 + (2 / 3) / 4) / 2)


def test_no_interim_results(tmp_path):
    d = tmp_path / "raw" / "p3v2_n400_r1_k2"
    d.mkdir(parents=True)
    body = json.dumps({"config": [400, 1, 2], "seed": 5001}).encode()
    (d / "seed5001.json").write_bytes(body)
    import hashlib
    (d / "seed5001.sha256").write_text(hashlib.sha256(body).hexdigest())
    r = RP.report(tmp_path)
    assert r.startswith("INCOMPLETO: 1/80") and "Δ" not in r


def test_full_report_shows_every_configuration(monkeypatch):
    rng = np.random.default_rng(0)
    dig = lambda v: "".join(map(str, v))
    recs = []
    for c in E.GRID:
        for s in E.SEEDS:
            y = rng.integers(0, 2, 500)
            noisy = lambda q: np.where(rng.random(500) < q, 1 - y, y)
            preds = {a: dig(noisy(0.10 if a == "r_to" else 0.25)) for a in E.ARMS}
            recs.append({"config": list(c), "seed": s, "y_true": dig(y), "oracle_pred": dig(y), "predictions": preds, "rows": {a: {} for a in E.ARMS},
                         "controls": {"r_to": {"z": 20.0}, "r_to_conv": {"z": 20.0, "true_groups_recovered": 8}}})
    monkeypatch.setattr(RP, "load", lambda root: recs)
    r = RP.report(None)
    assert all(f"| {E.unit_name(c)} | +" in r for c in E.GRID) and "**8/8**" in r and "Veredicto: SUPORTADA" in r and "graus de liberdade 72" in r
