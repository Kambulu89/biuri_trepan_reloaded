"""Reasoner: observabilidade (duração, axiomas inferidos) e fallback explícito."""
import pytest

owlready2 = pytest.importorskip("owlready2")

from core.ontology_reasoner import run_owl_reasoner


def _ontology_with_inferable_subclass(iri="http://test.org/infer.owl"):
    onto = owlready2.World().get_ontology(iri)
    with onto:
        class Part(owlready2.Thing): ...
        class has_part(owlready2.ObjectProperty):
            domain = [owlready2.Thing]; range = [Part]
        class Parent(owlready2.Thing):
            equivalent_to = [owlready2.Thing & has_part.some(Part)]
        class Child(owlready2.Thing):
            is_a = [has_part.some(Part)]
    return onto


def test_reasoner_reports_inferred_subclass_and_duration():
    report = run_owl_reasoner(_ontology_with_inferable_subclass())
    if not report["executed"]:
        pytest.skip(f"BLOCKED_BY_ENVIRONMENT: {report['error_type']}")
    assert report["reasoner_used"] is True
    assert report["reasoning_mode"] == "inferred"
    assert report["consistent"] is True
    assert report["duration_seconds"] >= 0.0
    assert ["Child", "Parent"] in report["inferred_subclass_relations"]
    assert report["inferred_axioms_count"] >= 1


def test_flat_ontology_reports_zero_inferred_axioms_honestly():
    onto = owlready2.World().get_ontology("http://test.org/flat.owl")
    with onto:
        class A(owlready2.Thing): ...
        class B(A): ...
    report = run_owl_reasoner(onto)
    if not report["executed"]:
        pytest.skip(f"BLOCKED_BY_ENVIRONMENT: {report['error_type']}")
    assert report["inferred_axioms_count"] == 0


def test_inconsistent_ontology_is_reported_not_hidden():
    onto = owlready2.World().get_ontology("http://test.org/bad.owl")
    with onto:
        class A(owlready2.Thing): ...
        class B(owlready2.Thing): ...
        owlready2.AllDisjoint([A, B])
        class AB(A, B): ...
    report = run_owl_reasoner(onto)
    if not report["executed"]:
        pytest.skip(f"BLOCKED_BY_ENVIRONMENT: {report['error_type']}")
    assert report["consistent"] is False
    assert "AB" in report["unsatisfiable_classes"] + report["inconsistent_classes"]


def test_failure_has_explicit_fallback_and_is_not_marked_used():
    report = run_owl_reasoner(None)
    assert report["executed"] is False
    assert report["reasoner_used"] is False
    assert report["reasoning_mode"] == "explicit_axioms_only"
    bad = run_owl_reasoner(_ontology_with_inferable_subclass("http://test.org/x.owl"), engine="nope")
    assert bad["executed"] is False and bad["reasoner_used"] is False


def _ontology_with_xsd_date(iri="http://test.org/dates.owl"):
    import datetime
    onto = owlready2.World().get_ontology(iri)
    with onto:
        class Registo(owlready2.Thing): ...
        class fecha(owlready2.DataProperty):
            domain = [Registo]; range = [datetime.date]
        r = Registo("r1"); r.fecha = [datetime.date(2019, 1, 13)]
    return onto


def test_xsd_date_is_not_a_reasoner_failure_and_original_is_untouched():
    """Regressão: HermiT recusa xsd:date (fora do mapa OWL 2) → antes a ontologia era rejeitada («O reasoner OWL DL falhou»)."""
    onto = _ontology_with_xsd_date()
    report = run_owl_reasoner(onto)
    if not report["executed"] and report["error_type"] in ("java_not_found",):
        pytest.skip("BLOCKED_BY_ENVIRONMENT: Java")
    assert report["executed"] is True and report["consistent"] is True, report["error"]
    assert report["datatype_workaround"] == ["http://www.w3.org/2001/XMLSchema#date"]
    import datetime
    assert onto.r1.fecha == [datetime.date(2019, 1, 13)]            # a ontologia original mantém o tipo xsd:date


def test_ontology_without_exotic_datatypes_has_no_workaround():
    report = run_owl_reasoner(_ontology_with_inferable_subclass("http://test.org/nodt.owl"))
    if not report["executed"]:
        pytest.skip(f"BLOCKED_BY_ENVIRONMENT: {report['error_type']}")
    assert report["datatype_workaround"] == []
