"""ARFF DATE: o formato declarado (SimpleDateFormat) manda; nunca se infere dia/mês do 1.º valor (regressão: '13/01/2019' vs '%m/%d/%Y')."""
import pandas as pd
import pytest

from core.arff_io import java_date_pattern_to_strftime, read_arff


def _write(tmp_path, decl, rows):
    p = tmp_path / "d.arff"
    p.write_text("@RELATION r\n@ATTRIBUTE x NUMERIC\n@ATTRIBUTE d DATE %s\n@ATTRIBUTE c {a,b}\n@DATA\n" % decl + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_declared_dayfirst_format_is_respected(tmp_path):
    df, _ = read_arff(_write(tmp_path, '"dd/MM/yyyy"', ["1,01/02/2019,a", "2,13/01/2019,b"]))
    assert list(df["d"]) == [pd.Timestamp("2019-02-01"), pd.Timestamp("2019-01-13")]       # 01/02 = 1 de fevereiro, não 2 de janeiro


def test_declared_monthfirst_format_is_respected(tmp_path):
    df, _ = read_arff(_write(tmp_path, '"MM/dd/yyyy"', ["1,01/02/2019,a"]))
    assert df["d"][0] == pd.Timestamp("2019-01-02")


def test_default_arff_format_and_missing(tmp_path):
    df, _ = read_arff(_write(tmp_path, "", ["1,2019-03-04T05:06:07,a", "2,?,b"]))
    assert df["d"][0] == pd.Timestamp("2019-03-04 05:06:07") and pd.isna(df["d"][1])


def test_value_not_matching_declared_format_gives_clear_error(tmp_path):
    with pytest.raises(ValueError, match="declara o formato"):
        read_arff(_write(tmp_path, '"dd/MM/yyyy"', ["1,2019-01-13,a"]))


def test_pattern_conversion():
    assert java_date_pattern_to_strftime("dd/MM/yyyy") == "%d/%m/%Y"
    assert java_date_pattern_to_strftime("yyyy-MM-dd'T'HH:mm:ss") == "%Y-%m-%dT%H:%M:%S"
    assert java_date_pattern_to_strftime("yyyy-MM-dd HH:mm:ss Z") is None


def test_missing_date_is_missing_not_an_invalid_date_in_the_dataset_contract(tmp_path):
    """Regressão: '?' num atributo DATE vira NaT; o contrato do dataset dizia «é datetime mas há valores que não são datas»."""
    from core.dataset_schema import build_schema, is_missing, read_arff_header, validate_schema
    p = _write(tmp_path, '"dd/MM/yyyy"', ["1,01/02/2019,a", "2,?,b", "3,13/01/2019,a", "4,05/03/2019,b"])
    df, _ = read_arff(p)
    assert is_missing(df["d"][1]) and not is_missing(df["d"][0])
    sch = build_schema(df, file_path=str(p), source_format="arff", arff_header=read_arff_header(p))
    codes = [i.code for i in validate_schema(sch, df).issues]
    assert "TYPE_DATETIME_INVALID" not in codes
