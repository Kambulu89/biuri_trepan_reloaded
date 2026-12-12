"""B4: medição de consultas fora do domínio OWL (não altera o núcleo)."""
import numpy as np

from core.ontology_semantic_graph import OntologyDomainConstraints
from validation.benchmark.b4_dominio_consultas import RecordingOracle, out_of_domain_report


class _Oracle:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


def _constraints():
    specs = {0: {"feature": "idade", "low": 0.0, "high": 120.0, "integer": True},
             2: {"feature": "flag", "low": 0.0, "high": 1.0, "integer": True}}
    return OntologyDomainConstraints(specs, 3)


def test_report_counts_rows_and_features_out_of_domain():
    Q = np.array([[30.0, 5.5, 1.0],      # válida
                  [30.5, 0.0, 0.0],      # idade não inteira
                  [-1.0, 0.0, 1.0],      # idade < 0
                  [40.0, 9.9, 2.0]])     # flag > 1
    r = out_of_domain_report(Q, _constraints(), ["idade", "x", "flag"])
    assert r["n_queries"] == 4 and r["constrained_features"] == 2
    assert r["fraction_invalid_rows"] == 0.75
    assert r["per_feature"] == {"idade": 0.5, "flag": 0.25}


def test_projection_makes_every_query_valid():
    Q = np.array([[30.5, 0.0, 0.4], [-3.0, 1.0, 7.0]])
    c = _constraints()
    assert out_of_domain_report(c.project(Q), c, ["idade", "x", "flag"])["fraction_invalid_rows"] == 0.0


def test_recording_oracle_keeps_answers_and_records_queries():
    o = RecordingOracle(_Oracle())
    X = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    assert list(o.predict(X)) == [1, 0] and np.allclose(o.predict_proba(X)[:, 1], [1, 0])
    assert o.queries(3).shape == (4, 3)


def test_inactive_constraints_report_nothing():
    r = out_of_domain_report(np.zeros((3, 2)), OntologyDomainConstraints({}, 2), ["a", "b"])
    assert r["fraction_invalid_rows"] == 0.0 and r["constrained_features"] == 0
