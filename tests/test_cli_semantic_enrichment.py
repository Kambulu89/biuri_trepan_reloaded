"""--semantic-enrichment na CLI de produção: desligado por omissão (argumentos iguais aos de antes) e, quando pedido,
passa o EnrichmentConfig por omissão a train_production_dataframe."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("biuri_cli", ROOT / "scripts" / "biuri_cli.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def _args(*extra):
    captured = {}

    def fake_main(argv):
        import argparse
        real_parse = argparse.ArgumentParser.parse_args

        def grab(self, args=None, namespace=None):
            ns = real_parse(self, args, namespace)
            captured["ns"] = ns
            raise SystemExit(0)
        argparse.ArgumentParser.parse_args = grab
        try:
            cli.main(argv)
        except SystemExit:
            pass
        finally:
            argparse.ArgumentParser.parse_args = real_parse
    fake_main(["train-production", "--data", "d.arff", "--target", "y", "--out", "o", *extra])
    return captured["ns"]


def test_default_is_off_and_kwargs_match_previous_behaviour():
    ns = _args()
    assert ns.semantic_enrichment is False
    kw = cli.production_kwargs(ns)
    assert kw["semantic_enrichment"] is None and kw["semantic_attribution"] is None
    assert set(kw) == {"target", "out_dir", "seed", "owl_path", "require_reasoner", "semantic_attribution", "semantic_enrichment", "oracle_builder"}
    assert kw["oracle_builder"] == "factory"                     # oráculo de referência por omissão


def test_flag_passes_default_enrichment_config():
    from core.semantic_enrichment import EnrichmentConfig
    ns = _args("--semantic-enrichment", "--seed", "3")
    kw = cli.production_kwargs(ns)
    assert kw["semantic_enrichment"] == EnrichmentConfig()
    assert kw["seed"] == 3


def test_train_production_receives_none_by_default(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, "load_tabular", lambda *a, **k: (None, {}))

    def fake_train(df, **kw):
        seen.update(kw)
        return {"evaluation": {"semantic_contribution_gate": {"status": "x"}, "semantic_attribution_guard": {"status": "y"}}}
    monkeypatch.setattr(cli, "train_production_dataframe", fake_train)
    cli.main(["train-production", "--data", "d.arff", "--target", "y", "--out", str(tmp_path)])
    assert seen["semantic_enrichment"] is None
