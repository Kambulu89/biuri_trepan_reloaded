"""Sessões ``.biuri``: um resultado (v3.4.3 ou v4) e os seus dados num ficheiro que se volta a abrir sem treinar.

Não usa pickle. O ficheiro é um ZIP com ``manifest.json`` (versão e sha256), ``session.json`` (valores simples e referências) e
``arrays/N.npy`` (matrizes numéricas, lidas com ``allow_pickle=False``). Só se criam objetos das classes da lista ``CLASSES``: um ficheiro
alterado pode dar um erro, mas não executa código. Os hashes detetam ficheiros estragados; não provam quem os criou.

Os geradores de números aleatórios e os modelos de densidade usados durante o treino ficam de fora: não servem depois dele. Ao gravar e ao
abrir, cada árvore e o Oracle têm de repetir as previsões guardadas.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier

FORMAT, VERSION = "biuri-session", 1
MAX_BYTES, MAX_MEMBERS, CHECK_ROWS = 4 * 1024 ** 3, 200_000, 200


class SessionError(ValueError):
    """O ficheiro não é uma sessão válida, está estragado ou não reproduz o resultado."""


class _Unsupported(TypeError):
    pass


class _RestoredPredict:
    """As classes do treino são criadas na altura; aqui basta que as folhas lineares, se existirem, mandem na previsão."""

    def predict(self, X):
        leaf = self.__dict__.get("sparse_leaf_")
        return leaf.predict(X) if leaf is not None else super().predict(X)

    def predict_proba(self, X):
        leaf = self.__dict__.get("sparse_leaf_")
        return leaf.predict_proba(X) if hasattr(leaf, "predict_proba") else super().predict_proba(X)


def _restored(cls: type) -> type:
    return type(cls.__name__, (_RestoredPredict, cls), {"__module__": cls.__module__, "__qualname__": cls.__qualname__})


_TREES = {"trepan_reloaded": (TrepanReloadedClassifier, _restored(TrepanReloadedClassifier)),
          "trepan": (TrepanOriginalClassifier, _restored(TrepanOriginalClassifier))}
# nome no ficheiro -> (módulo, classe). Nada fora desta lista se grava nem se cria.
CLASSES: Dict[str, Tuple[str, str]] = {
    "v4_outcome": ("core.reloaded_v4", "ReloadedV4Outcome"), "outcome": ("core.as_trepan", "ASTrepanOutcome"),
    "v4_options": ("core.reloaded_v4", "ReloadedV4Options"), "context": ("core.reloaded_v4", "ExplanationContext"),
    "result": ("core.benchmark.runner", "BenchmarkResult"), "semantics": ("core.v4.semantics", "V4Semantics"),
    "owl_constraints": ("core.v4.owl_projection", "OwlConstraints"), "owl_interval": ("core.v4.owl_projection", "Interval"),
    "conformal": ("core.v4.leaf_conformal", "LeafConformal"), "calibration": ("core.v4.calibration_unit", "CalibrationUnit"),
    "node": ("core.trepan_original", "_Node"), "constraints": ("core.trepan_original", "ConstraintSet"),
    "m_of_n": ("core.trepan_original", "MofNTest"), "literal": ("core.trepan_original", "Literal"),
    "oblique_test": ("core.v4.oblique_splits", "ObliqueTest"), "oblique_literal": ("core.v4.oblique_splits", "ObliqueLiteral"),
    "leaf_v2": ("core.v4.sparse_leaf_v2", "SparseLeafV2"), "leaf_v1": ("core.sparse_leaf_mdl", "SparseLeafMDL"),
    "leaf_choice": ("core.sparse_leaf_mdl", "LeafChoice"), "linear": ("core.sparse_leaf_mdl", "_Linear"),
    "c45": ("core.c45_j48_tree", "C45Classifier"), "c45_node": ("core.c45_j48_tree", "_C45Node"), "namespace": ("types", "SimpleNamespace"),
    "oracle": ("core.scientific_experiment_contract", "FrozenOracle"), "oracle_identity": ("core.scientific_experiment_contract", "OracleIdentity"),
    "label_mapped": ("core.mlp_calibrated", "_LabelMapped"), "prior_corrected": ("core.mlp_calibrated", "PriorCorrectedClassifier"),
    "pipeline": ("sklearn.pipeline", "Pipeline"), "scaler": ("sklearn.preprocessing._data", "StandardScaler"),
    "mlp": ("sklearn.neural_network._multilayer_perceptron", "MLPClassifier"), "binarizer": ("sklearn.preprocessing._label", "LabelBinarizer"),
}
# só servem durante o treino (ou são caches que se refazem)
DROPPED = {"_rng", "_random_state", "_optimizer", "parent_model", "global_distribution_model_", "_v4_models", "cached_oracle_", "_mofn_cache_"}


def _class(key: str) -> type:
    if key in _TREES:
        return _TREES[key][1]
    if key not in CLASSES:
        raise SessionError(f"A sessão tem um tipo desconhecido: {key!r}.")
    module, name = CLASSES[key]
    return getattr(importlib.import_module(module), name)


def _key(value: Any) -> Optional[str]:
    for key, (cls, _restored_cls) in _TREES.items():
        if isinstance(value, cls):
            return key
    names = [(c.__module__, c.__qualname__) for c in type(value).__mro__]
    by_class = {v: k for k, v in CLASSES.items()}
    # o executor deriva classes com o mesmo nome (para as observar); a primeira conhecida da hierarquia é a certa
    return next((by_class[n] for n in names if n in by_class), None)


class _Writer:
    def __init__(self):
        self.objects: List[Any] = []
        self.arrays: List[np.ndarray] = []
        self.ids: Dict[int, Dict[str, int]] = {}
        self.keep: List[Any] = []                      # impede que um id() seja reutilizado
        self.omitted: List[str] = []

    def encode(self, v: Any) -> Any:
        if v is None or isinstance(v, (bool, str)) or type(v) is int:
            return v
        if type(v) is float:
            return v if math.isfinite(v) else {"f": repr(v)}
        if isinstance(v, bytes):
            return {"b": v.hex()}
        if isinstance(v, np.generic):
            if v.dtype.kind not in "biufU":
                raise _Unsupported(str(v.dtype))
            return {"n": [v.dtype.str, self.encode(v.item())]}
        if isinstance(v, list):
            return [self.encode(x) for x in v]
        if type(v) is tuple:
            return {"t": [self.encode(x) for x in v]}
        if isinstance(v, (set, frozenset)):
            return {"s": [self.encode(x) for x in sorted(v, key=repr)], "z": isinstance(v, frozenset)}
        if isinstance(v, dict):
            return {"d": [[self.encode(k), self.encode(x)] for k, x in v.items()]}
        if id(v) in self.ids:
            return self.ids[id(v)]
        if isinstance(v, np.ndarray):
            if v.dtype.kind == "O":
                return {"o": [list(v.shape), [self.encode(x) for x in v.ravel()]]}
            if v.dtype.kind not in "biufU":
                raise _Unsupported(str(v.dtype))
            self.arrays.append(v)
            return self._remember(v, {"a": len(self.arrays) - 1})
        if isinstance(v, pd.DataFrame):
            return {"df": [[self.encode(c), self.encode(v[c].to_numpy())] for c in v.columns]}
        key = _key(v)
        if key is None:
            raise _Unsupported(f"{type(v).__module__}.{type(v).__qualname__}")
        self.objects.append(None)
        ref = self._remember(v, {"r": len(self.objects) - 1})
        self.objects[ref["r"]] = {"c": key, "s": self._state(key, v)}
        return ref

    def _remember(self, v, ref):
        self.ids[id(v)] = ref
        self.keep.append(v)
        return ref

    def _state(self, key: str, v: Any) -> Dict[str, Any]:
        out = {}
        for name, x in vars(v).items():
            if name in DROPPED:
                continue
            mark = (len(self.objects), len(self.arrays))
            try:
                out[name] = self.encode(x)
            except _Unsupported as exc:
                # um atributo que não se sabe gravar fica de fora; as previsões confirmam depois que não fazia falta
                del self.objects[mark[0]:], self.arrays[mark[1]:]
                self.ids = {i: r for i, r in self.ids.items() if r.get("r", -1) < mark[0] and r.get("a", -1) < mark[1]}
                self.omitted.append(f"{key}.{name}: {exc}")
        return out


class _Reader:
    def __init__(self, objects: List[Any], arrays: List[np.ndarray]):
        self.raw, self.arrays = objects, arrays
        kinds = [_class(o["c"]) for o in objects]
        self.objects = [cls.__new__(cls) for cls in kinds]                # sem correr nenhum construtor
        for target, o in zip(self.objects, objects):
            target.__dict__.update({str(k): self.decode(x) for k, x in o["s"].items()})

    def decode(self, v: Any) -> Any:
        if not isinstance(v, (list, dict)):
            return v
        if isinstance(v, list):
            return [self.decode(x) for x in v]
        if "r" in v:
            return self.objects[v["r"]]
        if "a" in v:
            return self.arrays[v["a"]]
        if "d" in v:
            return {self.decode(k): self.decode(x) for k, x in v["d"]}
        if "t" in v:
            return tuple(self.decode(x) for x in v["t"])
        if "n" in v:
            return np.dtype(v["n"][0]).type(self.decode(v["n"][1]))
        if "f" in v:
            return float(v["f"])
        if "o" in v:
            out = np.empty(len(v["o"][1]), dtype=object)
            for i, x in enumerate(v["o"][1]):
                out[i] = self.decode(x)
            return out.reshape(v["o"][0])
        if "df" in v:
            return pd.DataFrame({self.decode(c): self.decode(x) for c, x in v["df"]})
        if "s" in v:
            return (frozenset if v["z"] else set)(self.decode(x) for x in v["s"])
        if "b" in v:
            return bytes.fromhex(v["b"])
        raise SessionError("A sessão tem um valor que não se reconhece.")


def _probe(outcome) -> Dict[str, Any]:
    """Previsões de todas as árvores, do Oracle e dos conjuntos conformais em linhas do treino."""
    X = np.asarray(outcome.context.X_train, dtype=float)
    X = X[np.unique(np.linspace(0, len(X) - 1, min(CHECK_ROWS, len(X))).astype(int))]
    out = {f"model:{arm}": np.asarray(m.predict(X)).tolist() for arm, m in outcome.models.items() if hasattr(m, "root_")}
    out["oracle"] = np.asarray(outcome.context.oracle._model.predict(X)).tolist()      # sem somar às contagens de consultas
    conformal = getattr(outcome, "conformal", None)
    if conformal is not None and "base_v4" in outcome.models:
        out["conformal"] = conformal.predict_sets(X, outcome.models["base_v4"].predict(X))
    return json.loads(json.dumps(out))


def _versions() -> Dict[str, str]:
    import sklearn
    return {"numpy": np.__version__, "scikit-learn": sklearn.__version__}


def dumps(outcome, state: Dict[str, Any]) -> bytes:
    """``state``: o que a aplicação precisa além do resultado (dados carregados, modo, opções), só com valores que se saiba gravar."""
    if getattr(outcome, "context", None) is None:
        raise SessionError("Este resultado não guardou os dados de treino: não se pode gravar como sessão.")
    w = _Writer()
    try:
        body = {"outcome": w.encode(outcome), "state": w.encode(state)}
    except _Unsupported as exc:
        raise SessionError(f"A sessão tem um valor que não se sabe gravar: {exc}.") from exc
    members = {"session.json": json.dumps(dict(body, objects=w.objects, arrays=len(w.arrays), probe=_probe(outcome)), ensure_ascii=False,
                                          allow_nan=False).encode("utf-8")}
    for i, a in enumerate(w.arrays):
        buffer = io.BytesIO()
        np.save(buffer, a, allow_pickle=False)
        members[f"arrays/{i}.npy"] = buffer.getvalue()
    manifest = {"format": FORMAT, "version": VERSION, "libraries": _versions(), "omitted": sorted(set(w.omitted)),
                "sha256": {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        for name, data in members.items():
            z.writestr(name, data)
    return out.getvalue()


def loads(data: bytes) -> Tuple[Any, Dict[str, Any]]:
    """(resultado, estado). ``SessionError`` se o ficheiro não for uma sessão íntegra que repita as previsões guardadas."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_BYTES:
                raise SessionError("A sessão é demasiado grande.")
            manifest = json.loads(z.read("manifest.json"))
            if manifest.get("format") != FORMAT:
                raise SessionError("Este ficheiro não é uma sessão do BIURI.")
            if manifest.get("version") != VERSION:
                raise SessionError(f"Versão de sessão não suportada: {manifest.get('version')}.")
            hashes = manifest["sha256"]
            if sorted([*hashes, "manifest.json"]) != sorted(z.namelist()):
                raise SessionError("A sessão está incompleta ou foi alterada.")
            members = {n: z.read(n) for n in hashes}
        if any(hashlib.sha256(members[n]).hexdigest() != h for n, h in hashes.items()):
            raise SessionError("A sessão está estragada: o conteúdo não corresponde ao registo.")
        body = json.loads(members["session.json"])
        arrays = [np.load(io.BytesIO(members[f"arrays/{i}.npy"]), allow_pickle=False) for i in range(int(body["arrays"]))]
        reader = _Reader(body["objects"], arrays)
        outcome, state = reader.decode(body["outcome"]), reader.decode(body["state"])
        same = _probe(outcome) == body["probe"]
        if same:
            outcome.context.oracle.verify_unchanged()
    except SessionError:
        raise
    except Exception as exc:  # noqa: BLE001 - um ficheiro alheio pode falhar de qualquer forma; a causa segue na mensagem
        raise SessionError(f"Não foi possível abrir a sessão ({type(exc).__name__}: {exc}).") from exc
    if not same:
        raise SessionError(f"A sessão não repete as previsões guardadas. Foi gravada com {manifest.get('libraries')}; aqui há {_versions()}.")
    return outcome, state


def save_session(path: str, outcome, state: Dict[str, Any]) -> str:
    data = dumps(outcome, state)
    loads(data)                                         # só se grava o que se consegue voltar a abrir
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_session(path: str) -> Tuple[Any, Dict[str, Any]]:
    if os.path.getsize(path) > MAX_BYTES:
        raise SessionError("A sessão é demasiado grande.")
    with open(path, "rb") as handle:
        return loads(handle.read())


__all__ = ["SessionError", "save_session", "load_session", "dumps", "loads", "CLASSES"]
