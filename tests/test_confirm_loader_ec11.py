"""Carregador CONFIRM (``validation/confirm/loader.py``) e pré-processamento EC11 (``core/ec11_encoding.py``).

Só fixtures SINTÉTICAS genéricas escritas em ``tmp_path`` (nenhum dataset UCI é lido): numéricos, binários, nominais, ordinais, faltas,
duplicados, ZIP, vários ficheiros, colunas removidas (EC5), verificação de sha256 e erros explícitos.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from core.ec11_encoding import DataDictionary, FeatureSpec, deduplicate, dictionary_from_frame, encode, encode_target, token  # noqa: E402
from validation.benchmark import datasets as ds_mod  # noqa: E402
from validation.confirm import loader as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ==================================================================================================== EC11 (núcleo)
def _dict(**kw):
    feats = (FeatureSpec("idade", "numeric", missing=True), FeatureSpec("cor", "nominal", ("azul", "verde", "vermelho"), missing=True),
             FeatureSpec("nivel", "ordinal", ("baixo", "medio", "alto")), FeatureSpec("ativo", "binary", ("nao", "sim")))
    return DataDictionary(feats, "classe", ("neg", "pos"), **kw)


def _frame():
    return pd.DataFrame({"idade": ["30", "?", "41.5", "22"], "cor": ["verde", "azul", "?", "vermelho"], "nivel": ["alto", "baixo", "medio", "baixo"],
                         "ativo": ["sim", "nao", "sim", "nao"], "classe": ["pos", "neg", "pos", "neg"]})


def test_encoding_follows_the_dictionary_exactly():
    enc = encode(_frame(), _dict())
    assert enc.feature_names == ["idade", "idade__missing", "cor__azul", "cor__verde", "cor__vermelho", "cor__missing", "nivel", "ativo"]
    assert enc.X.tolist() == [[30.0, 0, 0, 1, 0, 0, 2, 1], [0.0, 1, 1, 0, 0, 0, 0, 0], [41.5, 0, 0, 0, 0, 1, 1, 1], [22.0, 0, 0, 0, 1, 0, 0, 0]]
    assert enc.audit["fitted_statistics"] == "none" and enc.audit["missing_per_attribute"] == {"idade": 1, "cor": 1}
    assert [o["source_column"] for o in enc.origins] == ["idade", "idade", "cor", "cor", "cor", "cor", "nivel", "ativo"]


def test_encoding_is_row_wise_so_any_split_gives_the_same_rows():
    """Sem estatísticas ajustadas: codificar subconjuntos dá exatamente as linhas correspondentes da codificação total (nada «vaza» entre partições)."""
    f, d = _frame(), _dict()
    full = encode(f, d).X
    for idx in ([0, 2], [1, 3], [3, 0, 1]):
        assert np.array_equal(encode(f.iloc[idx].reset_index(drop=True), d).X, full[idx])


def test_undeclared_levels_or_missing_values_are_explicit_errors():
    f = _frame()
    f.loc[0, "cor"] = "roxo"
    with pytest.raises(ValueError, match="não declarados"):
        encode(f, _dict())
    f = _frame()
    f.loc[1, "nivel"] = "?"
    with pytest.raises(ValueError, match="missing=true"):
        encode(f, _dict())
    f = _frame()
    f.loc[0, "idade"] = "trinta"
    with pytest.raises(ValueError, match="não numérico"):
        encode(f, _dict())


def test_target_order_and_errors():
    y, classes = encode_target(["pos", "neg", "pos"], _dict())
    assert classes == ["neg", "pos"] and y.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="não declaradas"):
        encode_target(["pos", "talvez"], _dict())
    with pytest.raises(ValueError, match="falta"):
        encode_target(["pos", "?"], _dict())


def test_tokens_are_canonical_for_numbers_and_strings():
    assert token(1) == token(1.0) == token("1") == token(" 1 ") == "1" and token(float("nan")) is None and token(None) is None
    d = DataDictionary((FeatureSpec("k", "nominal", (1, 2, 3)),), "y")
    assert encode(pd.DataFrame({"k": [2.0, "3", 1]}), d).X.tolist() == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]


def test_dictionary_validation():
    with pytest.raises(ValueError):
        FeatureSpec("b", "binary", ("so_um",))
    with pytest.raises(ValueError):
        FeatureSpec("n", "nominal", ())
    with pytest.raises(ValueError):
        FeatureSpec("x", "texto_livre")
    with pytest.raises(ValueError):
        DataDictionary((FeatureSpec("a"),), "a")
    d = _dict(drop=("id",))
    assert DataDictionary.from_dict(json.loads(json.dumps(d.to_dict()))) == d


def test_deduplication_counts_exact_and_conflicting():
    f = pd.concat([_frame(), _frame().iloc[[0]], _frame().iloc[[1]].assign(classe="pos")], ignore_index=True)
    out, audit = deduplicate(f, _dict())
    assert len(out) == 5 and audit == {"exact_duplicates_removed": 1, "conflicting_duplicate_groups_kept": 1}


def test_exploratory_dictionary_uses_arff_declarations_then_observed_levels():
    f = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": ["x", "y", "z"], "c": ["p", "q", "p"], "d": ["u", "v", "w"]})
    d = dictionary_from_frame(f, "alvo", declared_types={"d": "{w,v,u,t}"})
    kinds = {x.name: (x.kind, x.levels, x.missing) for x in d.features}
    assert kinds == {"a": ("numeric", (), True), "b": ("nominal", ("x", "y", "z"), False), "c": ("binary", ("p", "q"), False),
                     "d": ("nominal", ("w", "v", "u", "t"), False)}
    assert d.source == "inferred_from_data"
    assert dictionary_from_frame(f[["d"]], "alvo", declared_types={"d": "{w,v,u,t}"}).source == "declared_arff"


# ==================================================================================================== carregador CONFIRM
def _write_dataset(root: Path, dataset_id: str = "zq_sintetico", *, zipped: bool = False, two_files: bool = False, header: bool = False,
                   bad_sha: bool = False) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(90):
        cor = ["azul", "verde", "vermelho"][i % 3] if i % 11 else "?"
        idade = f"{18 + i}" if i % 13 else "?"
        rows.append([f"id{i}", idade, cor, ["baixo", "medio", "alto"][i % 3], ["nao", "sim"][i % 2], str(rng.integers(0, 9)),
                     "pos" if (i % 3 == 2) ^ (i % 5 == 0) else "neg"])
    rows.append(list(rows[0]))                     # duplicado exato (mesmo id) → removido
    cols = ["id", "idade", "cor", "nivel", "ativo", "fuga", "classe"]
    d = root / dataset_id
    (d / "raw").mkdir(parents=True)
    parts = [rows[:50], rows[50:]] if two_files else [rows]
    files = []
    for k, part in enumerate(parts):
        text = (",".join(cols) + "\n" if header else "") + "\n".join(",".join(r) for r in part) + "\n"
        name = f"dados_{k}.csv"
        if zipped:
            zp = d / "raw" / f"pacote_{k}.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr(name, text)
            files.append({"path": f"raw/{zp.name}", "member": name, "sha256": L.sha256_file(zp)})
        else:
            p = d / "raw" / name
            p.write_text(text)
            files.append({"path": f"raw/{name}", "sha256": L.sha256_file(p)})
    if bad_sha:
        files[0]["sha256"] = "0" * 64
    meta = {"dataset_id": dataset_id, "source": {"license": "CC BY 4.0", "url": "https://exemplo.invalid/dataset"}, "files": files,
            "format": {"delimiter": ",", "header": header, "columns": cols},
            "target": {"name": "classe", "classes": ["neg", "pos"]},
            "drop": [{"name": "id", "reason": "identificador"}, {"name": "fuga", "reason": "EC5: consequência do alvo"}],
            "na_tokens": ["?"],
            "features": [{"name": "idade", "kind": "numeric", "missing": True},
                         {"name": "cor", "kind": "nominal", "levels": ["azul", "verde", "vermelho"], "missing": True},
                         {"name": "nivel", "kind": "ordinal", "levels": ["baixo", "medio", "alto"]},
                         {"name": "ativo", "kind": "binary", "levels": ["nao", "sim"]}]}
    (d / L.DICTIONARY_FILE).write_text(json.dumps(meta, indent=1))
    return d


@pytest.mark.parametrize("zipped,two_files,header", [(False, False, False), (True, False, False), (True, True, True), (False, True, True)])
def test_loader_reads_csv_or_zip_one_or_many_files(tmp_path, zipped, two_files, header):
    _write_dataset(tmp_path, zipped=zipped, two_files=two_files, header=header)
    out = L.load_confirm("zq_sintetico", tmp_path)
    a = out["audit"]
    assert out["X"].shape == (90, 8) and np.isfinite(out["X"]).all() and out["classes"] == ["neg", "pos"]
    assert a["rows_raw"] == 91 and a["rows_final"] == 90 and a["EC7"]["exact_duplicates_removed"] == 1
    assert a["EC5_dropped_columns"] == ["id", "fuga"] and "fuga" not in " ".join(out["feature_names"])
    assert all(f["verified"] for f in a["files"]) and a["EC6_ok"] and set(a["EC6_missing_fraction_per_attribute"]) == {"idade", "cor"}
    assert a["EC11"]["fitted_statistics"] == "none" and sum(a["class_counts"].values()) == 90


def test_same_content_gives_the_same_matrix_whatever_the_file_layout(tmp_path):
    outs = []
    for k, kw in enumerate([dict(), dict(zipped=True, two_files=True, header=True)]):
        root = tmp_path / f"r{k}"
        _write_dataset(root, **kw)
        outs.append(L.load_confirm("zq_sintetico", root))
    assert np.array_equal(outs[0]["X"], outs[1]["X"]) and np.array_equal(outs[0]["y"], outs[1]["y"])


def test_sha256_mismatch_and_undeclared_columns_are_refused(tmp_path):
    _write_dataset(tmp_path / "a", bad_sha=True)
    with pytest.raises(ValueError, match="sha256"):
        L.load_confirm("zq_sintetico", tmp_path / "a")
    assert L.load_confirm("zq_sintetico", tmp_path / "a", verify=False)["X"].shape[0] == 90
    d = _write_dataset(tmp_path / "b")
    meta = json.loads((d / L.DICTIONARY_FILE).read_text())
    meta["drop"] = meta["drop"][:1]                                               # «fuga» deixa de estar declarada
    (d / L.DICTIONARY_FILE).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sem declaração"):
        L.load_confirm("zq_sintetico", tmp_path / "b")


def test_register_adds_confirm_specs_without_touching_dev_datasets(tmp_path):
    _write_dataset(tmp_path, dataset_id="zq_conf_a")
    _write_dataset(tmp_path, dataset_id="zq_conf_b", zipped=True)
    before = {k: v for k, v in ds_mod.REGISTRY.items()}
    try:
        assert L.discover(tmp_path) == ["zq_conf_a", "zq_conf_b"] and L.register(tmp_path) == ["zq_conf_a", "zq_conf_b"]
        spec = ds_mod.REGISTRY["zq_conf_b"]
        assert spec.kind == L.CONFIRM_KIND and not spec.ranking_eligible
        ds, target, classes = spec.load()
        assert ds.X.shape == (90, 8) and target == "classe" and classes == ["neg", "pos"]
        assert spec.ontology_path.name == "zq_conf_b.owl"
        for k, v in before.items():
            assert ds_mod.REGISTRY[k] is v
    finally:
        for k in ("zq_conf_a", "zq_conf_b"):
            ds_mod.REGISTRY.pop(k, None)


def test_empty_confirm_folder_registers_nothing(tmp_path):
    assert L.discover(tmp_path / "nao_existe") == [] and L.discover(tmp_path) == []


def test_agnosticism_checker_still_passes():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_dataset_agnosticism.py")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ==================================================================================================== AS-TREPAN com dados mistos/ausentes
def test_as_trepan_runs_on_a_mixed_dataset_with_missing_values(tmp_path):
    import core.as_trepan as AT
    from core.benchmark.semantic import GroupSemanticProvider
    from test_agnosticism_contract import fast_cfg
    _write_dataset(tmp_path)
    out = L.load_confirm("zq_sintetico", tmp_path)
    ds, _, info = AT.dataset_from_table(out["X"], out["y"], out["feature_names"])
    assert info is None                                                            # já codificado ⇒ caminho numérico direto
    names = out["feature_names"]
    prov = GroupSemanticProvider({"Perfil": [n for n in names if n.startswith(("idade", "ativo"))],
                                  "Aparencia": [n for n in names if n.startswith(("cor", "nivel"))]})
    res = AT.run_as_trepan(ds, prov, seed=7, config=fast_cfg())
    m = res.metrics()
    assert set(m) == set(AT.GUI_ARM_IDS) and not res.result.skipped
    assert m["as_trepan"]["v34_decision"] in ("reloaded", "fallback_gate", "fallback_ineligible")


def test_attribute_level_groups_expand_to_the_encoded_value_columns():
    """Ontologia por atributo (Doc. 9) → colunas codificadas pelas origens; os indicadores de falta ficam fora por omissão."""
    from core.ec11_encoding import expand_groups_to_encoded
    enc = encode(_frame(), _dict())
    audit = {}
    g = expand_groups_to_encoded({"Perfil": ["idade", "ativo"], "Aspeto": ["cor", "nivel"]}, enc.origins, audit=audit)
    assert g == {"Perfil": ["idade", "ativo"], "Aspeto": ["cor__azul", "cor__verde", "cor__vermelho", "nivel"]}
    assert not any(c.endswith("__missing") for v in g.values() for c in v) and audit["rejected_groups"] == {}
    with pytest.raises(ValueError, match="sem colunas"):
        expand_groups_to_encoded({"X": ["inexistente", "idade"]}, enc.origins)


def test_missing_indicators_only_enter_when_the_ontology_declares_absence():
    from core.ec11_encoding import expand_groups_to_encoded
    enc = encode(_frame(), _dict())
    g = expand_groups_to_encoded({"Perfil": ["idade", "ativo"], "Aspeto": ["cor", "nivel"]}, enc.origins, include_missing_indicators=True)
    assert g == {"Perfil": ["idade", "idade__missing", "ativo"], "Aspeto": ["cor__azul", "cor__verde", "cor__vermelho", "cor__missing", "nivel"]}
    assert sorted(c for v in g.values() for c in v) == sorted(enc.feature_names)
    roles = {o["name"]: o["role"] for o in enc.origins}
    assert roles["idade__missing"] == roles["cor__missing"] == "missing_indicator" and roles["cor__azul"] == "value"


def test_a_group_needs_two_distinct_original_attributes():
    """Um único atributo categórico explodido em várias colunas one-hot não é um grupo semântico (nem repetido no grupo)."""
    from core.ec11_encoding import expand_groups_to_encoded
    enc = encode(_frame(), _dict())
    audit = {}
    g = expand_groups_to_encoded({"SoCor": ["cor"], "CorRepetida": ["cor", "cor"], "Valido": ["cor", "nivel"]}, enc.origins, audit=audit)
    assert g == {"Valido": ["cor__azul", "cor__verde", "cor__vermelho", "nivel"]}
    assert set(audit["rejected_groups"]) == {"SoCor", "CorRepetida"} and audit["min_attributes"] == 2
    with pytest.raises(ValueError):
        expand_groups_to_encoded({"G": ["cor", "nivel"]}, enc.origins, min_attributes=0)


# ==================================================================================================== formatos publicados
def _write(tmp_path, meta, name, data):
    d = tmp_path / "ds"
    (d / "raw").mkdir(parents=True, exist_ok=True)
    (d / "raw" / name).write_bytes(data)
    (d / "dictionary.json").write_text(json.dumps(meta), encoding="utf-8")


def test_nested_zip_and_target_given_as_one_indicator_per_class(tmp_path):
    import io
    inner, outer = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("d.csv", "1.5,1,0\n2.5,0,1\n3.5,0,1\n")
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("in.zip", inner.getvalue())
    meta = {"dataset_id": "ds", "files": [{"path": "raw/o.zip", "member": ["in.zip", "d.csv"]}],
            "format": {"delimiter": ",", "header": False, "columns": ["a", "f1", "f2"]}, "features": [{"name": "a", "kind": "numeric"}],
            "target": {"name": "k", "classes": ["um", "dois"], "indicators": {"f1": "um", "f2": "dois"}}}
    _write(tmp_path, meta, "o.zip", outer.getvalue())
    out = L.load_confirm("ds", tmp_path)
    assert out["y"].tolist() == [0, 1, 1] and out["X"].ravel().tolist() == [1.5, 2.5, 3.5] and out["feature_names"] == ["a"]
    for bad in ("1,1,1\n", "1,0,0\n"):
        _write(tmp_path, {**meta, "files": [{"path": "raw/d.csv"}]}, "d.csv", bad.encode())
        with pytest.raises(ValueError, match="exatamente uma classe"):
            L.load_confirm("ds", tmp_path)


def test_header_comments_with_an_open_quote_do_not_swallow_data_lines(tmp_path):
    meta = {"dataset_id": "ds", "files": [{"path": "raw/d.arff"}], "format": {"delimiter": ",", "header": False, "columns": ["a", "k"], "skip_rows": 3},
            "features": [{"name": "a", "kind": "numeric"}], "target": {"name": "k", "classes": ["x", "z"]}}
    _write(tmp_path, meta, "d.arff", b'% "titulo sem fecho\n\n@DATA\n1,x\n2,z\n')
    assert L.load_confirm("ds", tmp_path)["X"].ravel().tolist() == [1.0, 2.0]
