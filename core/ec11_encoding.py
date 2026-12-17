"""Pré-processamento EC11 (Doc. 8): codificação por DICIONÁRIO DE DADOS, sem nenhuma estatística aprendida dos dados.

Regras (iguais para qualquer tabela; nada depende da identidade, dimensão ou nº de classes do dataset):
  * ``numeric``  → a própria coluna (float);
  * ``binary``   → uma coluna 0/1 (1 = segundo nível declarado);
  * ``nominal``  → one-hot com o vocabulário DECLARADO (``<atributo>__<nível>``, pela ordem do dicionário);
  * ``ordinal``  → o índice do nível na ordem declarada (0..L−1).
Valores em falta (EC6/EC11): só são aceites em atributos declarados com ``missing: true``. Recebem um valor constante declarado (``fill``;
0 por omissão, −1 nos ordinais) e uma coluna indicadora ``<atributo>__missing`` (nos nominais: o nível «em falta» é a própria coluna
indicadora, ficando o one-hot a zeros). Um nível não declarado, ou uma falta num atributo não declarado como tal, é um ERRO explícito (nunca se
inventa uma categoria nem se imputa às escondidas). Como nada é ajustado, a mesma transformação vale para treino, validação e teste.

Os dicionários vêm do dicionário de dados publicado (fase confirmatória), das declarações do cabeçalho ARFF ou — só no uso exploratório —
são inferidos dos níveis observados (``source="inferred_from_data"``, registado na auditoria).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

KINDS = ("numeric", "binary", "nominal", "ordinal")
DEFAULT_NA_TOKENS = ("?", "", "NA", "N/A", "nan", "NaN", "null", "None")
SOURCES = ("published_dictionary", "declared_arff", "inferred_from_data")


def token(value: Any) -> Optional[str]:
    """Representação canónica de um valor categórico (``None`` = em falta). ``1``, ``1.0`` e ``"1"`` dão o mesmo token."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return None
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip()


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str = "numeric"
    levels: Tuple[str, ...] = ()
    missing: bool = False
    fill: Optional[float] = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"tipo de atributo desconhecido em {self.name!r}: {self.kind!r} (válidos: {KINDS})")
        levels = tuple(token(v) for v in self.levels)
        object.__setattr__(self, "levels", levels)
        if self.kind in ("nominal", "ordinal") and len(levels) < 1:
            raise ValueError(f"{self.name!r}: atributo {self.kind} sem níveis declarados.")
        if self.kind == "binary" and len(levels) != 2:
            raise ValueError(f"{self.name!r}: atributo binário exige exatamente 2 níveis declarados.")
        if len(set(levels)) != len(levels) or any(v is None for v in levels):
            raise ValueError(f"{self.name!r}: níveis repetidos ou vazios.")

    @property
    def fill_value(self) -> float:
        if self.fill is not None:
            return float(self.fill)
        return -1.0 if self.kind == "ordinal" else 0.0

    def output_names(self) -> List[str]:
        if self.kind == "nominal":
            names = [f"{self.name}__{lv}" for lv in self.levels]
        else:
            names = [self.name]
        return names + ([f"{self.name}__missing"] if self.missing else [])


@dataclass(frozen=True)
class DataDictionary:
    features: Tuple[FeatureSpec, ...]
    target: str
    classes: Tuple[str, ...] = ()
    drop: Tuple[str, ...] = ()
    na_tokens: Tuple[str, ...] = DEFAULT_NA_TOKENS
    source: str = "published_dictionary"

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(f if isinstance(f, FeatureSpec) else FeatureSpec(**f) for f in self.features))
        object.__setattr__(self, "classes", tuple(token(c) for c in self.classes))
        object.__setattr__(self, "drop", tuple(str(d) for d in self.drop))
        object.__setattr__(self, "na_tokens", tuple(str(t) for t in self.na_tokens))
        if self.source not in SOURCES:
            raise ValueError(f"origem do dicionário desconhecida: {self.source!r}")
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError("atributos repetidos no dicionário.")
        if self.target in names or self.target in self.drop:
            raise ValueError("o alvo não pode ser também atributo ou coluna removida.")
        if set(names) & set(self.drop):
            raise ValueError("um atributo não pode estar declarado e removido ao mesmo tempo.")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DataDictionary":
        target = d["target"]
        if isinstance(target, Mapping):
            classes, target = target.get("classes", ()), target["name"]
        else:
            classes = d.get("classes", ())
        drop = [x["name"] if isinstance(x, Mapping) else x for x in d.get("drop", ())]
        feats = [FeatureSpec(name=f["name"], kind=f.get("kind", f.get("type", "numeric")), levels=tuple(f.get("levels", ())),
                             missing=bool(f.get("missing", False)), fill=f.get("fill")) for f in d["features"]]
        return cls(tuple(feats), str(target), tuple(classes), tuple(drop), tuple(d.get("na_tokens", DEFAULT_NA_TOKENS)),
                   d.get("dictionary_source", "published_dictionary"))

    def to_dict(self) -> Dict[str, Any]:
        return {"target": {"name": self.target, "classes": list(self.classes)}, "drop": list(self.drop), "na_tokens": list(self.na_tokens),
                "dictionary_source": self.source, "features": [asdict(f) | {"levels": list(f.levels)} for f in self.features]}

    def output_names(self) -> List[str]:
        return [n for f in self.features for n in f.output_names()]

    def origins(self) -> List[Dict[str, str]]:
        """Para cada coluna codificada: o atributo de origem (para mapear grupos/ontologia ao atributo, não ao nível)."""
        out = []
        for f in self.features:
            names = f.output_names()
            for k, n in enumerate(names):
                role = "missing_indicator" if (f.missing and k == len(names) - 1) else "value"
                out.append({"name": n, "source_column": f.name, "kind": f.kind, "role": role})
        return out


@dataclass
class Encoded:
    X: np.ndarray
    feature_names: List[str]
    origins: List[Dict[str, str]]
    audit: Dict[str, Any] = field(default_factory=dict)


def _is_missing(v: Any, na: Iterable[str]) -> bool:
    t = token(v)
    return t is None or t in na


def encode(frame: pd.DataFrame, dictionary: DataDictionary) -> Encoded:
    """Transforma as colunas de atributos de ``frame`` segundo o dicionário (o alvo e as colunas ``drop`` são ignorados)."""
    na = set(dictionary.na_tokens)
    missing_cols = [f.name for f in dictionary.features if f.name not in frame.columns]
    if missing_cols:
        raise ValueError(f"colunas do dicionário ausentes nos dados: {missing_cols}")
    n = len(frame)
    blocks: List[np.ndarray] = []
    audit: Dict[str, Any] = {"dictionary_source": dictionary.source, "n_rows": int(n), "missing_per_attribute": {}, "fitted_statistics": "none"}
    for f in dictionary.features:
        raw = frame[f.name].tolist()
        miss = np.array([_is_missing(v, na) for v in raw], dtype=bool)
        if miss.any():
            audit["missing_per_attribute"][f.name] = int(miss.sum())
            if not f.missing:
                raise ValueError(f"atributo {f.name!r} tem {int(miss.sum())} valores em falta mas não está declarado com missing=true.")
        if f.kind == "numeric":
            col = np.full(n, f.fill_value, dtype=float)
            for i, v in enumerate(raw):
                if not miss[i]:
                    try:
                        col[i] = float(v)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"valor não numérico no atributo numérico {f.name!r}: {v!r}") from exc
            if not np.isfinite(col).all():
                raise ValueError(f"valor infinito no atributo {f.name!r}.")
            cols = [col]
        else:
            toks = [None if miss[i] else token(v) for i, v in enumerate(raw)]
            unknown = sorted({t for t in toks if t is not None and t not in f.levels})
            if unknown:
                raise ValueError(f"níveis não declarados no atributo {f.name!r}: {unknown[:10]}")
            if f.kind == "nominal":
                cols = [np.array([1.0 if t == lv else 0.0 for t in toks]) for lv in f.levels]
            elif f.kind == "binary":
                cols = [np.array([f.fill_value if t is None else (1.0 if t == f.levels[1] else 0.0) for t in toks])]
            else:  # ordinal
                index = {lv: k for k, lv in enumerate(f.levels)}
                cols = [np.array([f.fill_value if t is None else float(index[t]) for t in toks])]
        if f.missing:
            cols.append(miss.astype(float))
        blocks.append(np.column_stack(cols))
    X = np.hstack(blocks) if blocks else np.empty((n, 0))
    names = dictionary.output_names()
    assert X.shape[1] == len(names)
    return Encoded(X, names, dictionary.origins(), audit)


def encode_target(values: Sequence[Any], dictionary: DataDictionary) -> Tuple[np.ndarray, List[str]]:
    """Códigos 0..K−1 pela ordem das classes declaradas (ou ordenadas, se o dicionário não as declarar). Rótulo em falta ou não declarado = erro."""
    toks = [token(v) for v in values]
    if any(t is None or t in set(dictionary.na_tokens) for t in toks):
        raise ValueError("o alvo tem valores em falta: retire essas linhas antes (alvo nunca é imputado).")
    classes = list(dictionary.classes) or sorted(set(toks))
    index = {c: k for k, c in enumerate(classes)}
    unknown = sorted(set(toks) - set(index))
    if unknown:
        raise ValueError(f"classes não declaradas no alvo: {unknown[:10]}")
    return np.array([index[t] for t in toks], dtype=int), classes


def deduplicate(frame: pd.DataFrame, dictionary: DataDictionary) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """EC7: remove linhas EXATAMENTE duplicadas (atributos + alvo, após ``drop``; mantém a 1.ª ocorrência) e conta os grupos de atributos
    iguais com rótulos diferentes (mantidos). Comparação por tokens canónicos (falta = mesmo token)."""
    cols = [f.name for f in dictionary.features]
    canon = frame[cols + [dictionary.target]].apply(lambda s: s.map(lambda v: "\x00NA" if _is_missing(v, dictionary.na_tokens) else token(v)))
    dup = canon.duplicated(keep="first")
    kept = canon[~dup]
    feat_dup = kept.duplicated(subset=cols, keep=False)
    conflicting = int(kept[feat_dup].groupby(cols)[dictionary.target].nunique().gt(1).sum()) if feat_dup.any() else 0
    return frame[~dup.to_numpy()].reset_index(drop=True), {"exact_duplicates_removed": int(dup.sum()),
                                                          "conflicting_duplicate_groups_kept": conflicting}


def _parse_arff_levels(kind: Any) -> Optional[List[str]]:
    if isinstance(kind, (list, tuple)):
        return [token(v) for v in kind]
    s = str(kind).strip()
    if s.startswith("{") and s.endswith("}"):
        return [token(v.strip().strip("'\"")) for v in s[1:-1].split(",")]
    return None


def dictionary_from_frame(frame: pd.DataFrame, target: str, declared_types: Optional[Mapping[str, Any]] = None,
                          na_tokens: Sequence[str] = DEFAULT_NA_TOKENS) -> DataDictionary:
    """Dicionário para uso EXPLORATÓRIO (GUI): tipos/níveis declarados no ARFF quando existem; senão, uma coluna é numérica se todos os valores
    presentes forem números, e nominal (níveis observados, ordenados) caso contrário. ``missing`` = há faltas na coluna. Nunca usado no confirmatório
    (aí o dicionário publicado é obrigatório)."""
    declared_types = dict(declared_types or {})
    feats: List[FeatureSpec] = []
    any_declared, any_inferred = False, False
    for c in frame.columns:
        if c == target:
            continue
        vals = frame[c].tolist()
        miss = [_is_missing(v, na_tokens) for v in vals]
        present = [v for v, m in zip(vals, miss) if not m]
        levels = _parse_arff_levels(declared_types.get(c)) if c in declared_types else None
        if levels:
            any_declared = True
            kind = "binary" if len(levels) == 2 else "nominal"
            feats.append(FeatureSpec(str(c), kind, tuple(levels), missing=any(miss)))
            continue
        if c in declared_types and str(declared_types[c]).lower() in ("numeric", "real", "integer"):
            any_declared = True
            feats.append(FeatureSpec(str(c), "numeric", missing=any(miss)))
            continue
        any_inferred = True
        try:
            [float(v) for v in present]
            feats.append(FeatureSpec(str(c), "numeric", missing=any(miss)))
        except (TypeError, ValueError):
            obs = sorted({token(v) for v in present})
            feats.append(FeatureSpec(str(c), "binary" if len(obs) == 2 else "nominal", tuple(obs), missing=any(miss)))
    source = "inferred_from_data" if any_inferred else ("declared_arff" if any_declared else "inferred_from_data")
    return DataDictionary(tuple(feats), str(target), (), (), tuple(na_tokens), source)


MIN_GROUP_ATTRIBUTES = 2


def expand_groups_to_encoded(groups: Mapping[str, Sequence[str]], origins: Sequence[Mapping[str, str]], *,
                             include_missing_indicators: bool = False, min_attributes: int = MIN_GROUP_ATTRIBUTES,
                             audit: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
    """Grupos definidos por ATRIBUTO de domínio (protocolo do Doc. 9: a ontologia descreve atributos, não a codificação técnica) → grupos sobre
    as COLUNAS codificadas. Determinístico e genérico:

    * os valores codificados de um atributo (one-hot, binário, ordinal, numérico) herdam o grupo do atributo;
    * as colunas técnicas ``<atributo>__missing`` ficam FORA por omissão (a ausência de registo não é uma propriedade do conceito); só entram
      com ``include_missing_indicators=True``, quando a ontologia declara explicitamente um conceito de ausência;
    * um grupo só é válido se juntar pelo menos ``min_attributes`` (2) atributos ORIGINAIS distintos — um único atributo categórico «explodido» em
      várias colunas one-hot não é um grupo semântico. Grupos inválidos são omitidos e registados em ``audit["rejected_groups"]``;
    * um atributo sem colunas codificadas é um erro explícito.
    """
    if int(min_attributes) < 1:
        raise ValueError("min_attributes tem de ser ≥ 1.")
    by_source: Dict[str, List[str]] = {}
    for o in origins:
        if o.get("role", "value") == "missing_indicator" and not include_missing_indicators:
            by_source.setdefault(str(o["source_column"]), [])
            continue
        by_source.setdefault(str(o["source_column"]), []).append(str(o["name"]))
    unknown = sorted({str(a) for members in groups.values() for a in members} - set(by_source))
    if unknown:
        raise ValueError(f"atributos dos grupos sem colunas codificadas: {unknown[:10]}")
    out: Dict[str, List[str]] = {}
    rejected: Dict[str, str] = {}
    for g, members in groups.items():
        attrs = list(dict.fromkeys(str(a) for a in members))
        if len(attrs) < int(min_attributes):
            rejected[str(g)] = f"junta {len(attrs)} atributo(s) original(is) distinto(s) (mínimo {int(min_attributes)})"
            continue
        out[str(g)] = [c for a in attrs for c in by_source[a]]
    if audit is not None:
        audit.update(rejected_groups=rejected, include_missing_indicators=bool(include_missing_indicators), min_attributes=int(min_attributes))
    return out


__all__ = ["KINDS", "DEFAULT_NA_TOKENS", "SOURCES", "token", "FeatureSpec", "DataDictionary", "Encoded", "encode", "encode_target",
           "deduplicate", "dictionary_from_frame", "expand_groups_to_encoded", "MIN_GROUP_ATTRIBUTES"]
