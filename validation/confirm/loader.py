"""Carregador GENÉRICO dos datasets CONFIRM: ``data/confirm/<id>/dictionary.json`` (metadados) + ``data/confirm/<id>/raw/`` (ficheiros UCI).

Acrescentar um dataset confirmatório = acrescentar DADOS + METADADOS (nunca código). O ``dictionary.json`` declara, ANTES de qualquer resultado:

    {
      "dataset_id": "<id>",
      "source": {"uci_id": 0, "doi": "...", "license": "CC BY 4.0", "url": "...", "downloaded": "AAAA-MM-DD"},
      "files": [{"path": "raw/<ficheiro>.zip", "member": "<ficheiro dentro do zip>", "sha256": "<do ficheiro em raw/>"}],
      "format": {"delimiter": ",", "header": false, "columns": ["a1", "...", "classe"], "encoding": "utf-8", "skip_rows": 0},
      "target": {"name": "classe", "classes": ["...", "..."]},          # opcional "indicators": {"coluna 0/1": "classe", ...}
                                                                         # ou "map": {"código publicado": "classe", ...}
      "drop": [{"name": "duration", "reason": "EC5: fuga documentada"}, {"name": "id", "reason": "identificador"}],
      "na_tokens": ["?", ""],
      "features": [{"name": "a1", "kind": "numeric"}, {"name": "a2", "kind": "nominal", "levels": ["x", "y"], "missing": true}, ...]
    }

Pipeline (tudo determinístico e sem estatísticas aprendidas — EC11): ler os ficheiros declarados (CSV/TSV, dentro ou fora de ZIP; vários
ficheiros são concatenados pela ordem declarada) → verificar o ``sha256`` de cada ficheiro → remover as colunas ``drop`` (EC5/identificadores)
→ EC7 (duplicados exatos removidos e contados; conflituantes mantidos e contados) → EC6 (fração de faltas por atributo, limite 30 %) →
codificação EC11 pelo dicionário (``core/ec11_encoding.py``) → alvo pela ordem declarada das classes.
A ontologia do dataset (Doc. 9) fica em ``validation/benchmark/ontologies/<id>.owl`` (congelada por hash), como nos restantes datasets.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from core.ec11_encoding import DataDictionary, deduplicate, encode, encode_target
from validation.benchmark import datasets as ds_mod

ROOT = Path(__file__).resolve().parents[2]
CONFIRM_DIR = ROOT / "data" / "confirm"
DICTIONARY_FILE = "dictionary.json"
EC6_MAX_MISSING_PER_ATTRIBUTE = 0.30
CONFIRM_KIND = "real_confirm"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_dictionary(dataset_dir: Path) -> Dict[str, Any]:
    path = Path(dataset_dir) / DICTIONARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"falta {path} (metadados do dataset: tipos, níveis, classes, colunas a remover, ficheiros e sha256).")
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in ("files", "format", "target", "features"):
        if key not in meta:
            raise ValueError(f"{path}: campo obrigatório em falta: {key!r}")
    return meta


def _read_bytes(dataset_dir: Path, entry: Dict[str, Any], *, verify: bool) -> Tuple[bytes, Dict[str, Any]]:
    path = Path(dataset_dir) / entry["path"]
    if not path.exists():
        raise FileNotFoundError(f"ficheiro bruto em falta: {path}")
    digest = sha256_file(path)
    expected = entry.get("sha256")
    if verify and expected and digest != expected:
        raise ValueError(f"sha256 de {path.name} não confere (esperado {expected[:12]}…, obtido {digest[:12]}…): ficheiro diferente do registado.")
    info = {"path": entry["path"], "sha256": digest, "sha256_declared": expected, "verified": bool(expected) and digest == expected}
    if path.suffix.lower() == ".zip":
        member = entry.get("member")
        if not member:
            raise ValueError(f"{path.name}: ZIP sem 'member' declarado no dicionário.")
        data = path.read_bytes()
        for name in [member] if isinstance(member, str) else member:             # lista: um ZIP dentro de outro
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                data = zf.read(name)
        info["member"] = member
        return data, info
    return path.read_bytes(), info


def read_raw_frame(dataset_dir: Path, meta: Dict[str, Any], *, verify: bool = True) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Lê os ficheiros declarados como TEXTO (sem conversão automática de tipos: a interpretação é só a do dicionário)."""
    fmt = meta["format"]
    frames, infos = [], []
    for entry in meta["files"]:
        data, info = _read_bytes(dataset_dir, entry, verify=verify)
        if int(fmt.get("skip_rows", 0)):                     # linhas físicas: uma aspa num comentário do cabeçalho não pode juntar linhas
            data = b"".join(data.splitlines(keepends=True)[int(fmt["skip_rows"]):])
        frame = pd.read_csv(io.BytesIO(data), sep=fmt.get("delimiter", ","), header=0 if fmt.get("header", False) else None,
                            names=None if fmt.get("header", False) else fmt.get("columns"), dtype=str, keep_default_na=False,
                            encoding=fmt.get("encoding", "utf-8"),
                            skipinitialspace=bool(fmt.get("skip_initial_space", True)), engine="python")
        if fmt.get("header", False) and fmt.get("columns"):
            if list(frame.columns) != list(fmt["columns"]):
                frame.columns = list(fmt["columns"])
        frames.append(frame)
        infos.append(info | {"rows": int(len(frame))})
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return frame, infos


def _join_indicator_target(frame: pd.DataFrame, target: Dict[str, Any]) -> pd.DataFrame:
    """Alvo publicado como uma coluna 0/1 por classe (``target.indicators``: coluna → classe): exatamente um 1 por linha, senão erro."""
    cols = list(target["indicators"])
    bits = frame[cols].apply(lambda c: c.map(lambda v: str(v).strip()))
    if not bits.isin(["0", "1"]).all(axis=None) or not ((bits == "1").sum(axis=1) == 1).all():
        raise ValueError("alvo por indicadores: cada linha tem de ter exatamente uma classe a 1.")
    names = np.array([target["indicators"][c] for c in cols])
    return frame.drop(columns=cols).assign(**{target["name"]: names[(bits == "1").to_numpy().argmax(axis=1)]})


def _map_target(frame: pd.DataFrame, target: Dict[str, Any]) -> pd.DataFrame:
    """Renomeia ou junta códigos publicados do alvo (``target.map``: código → classe); um código sem destino é um erro."""
    codes = frame[target["name"]].map(lambda v: str(v).strip())
    unknown = sorted(set(codes) - set(target["map"]))
    if unknown:
        raise ValueError(f"códigos do alvo sem destino em target.map: {unknown[:10]}")
    return frame.assign(**{target["name"]: codes.map(target["map"])})


def load_confirm(dataset_id: str, root: Path = CONFIRM_DIR, *, verify: bool = True) -> Dict[str, Any]:
    """Carrega um dataset CONFIRM. Devolve X, y, nomes, alvo, classes, origens das colunas e a auditoria (ficheiros, EC5, EC6, EC7, EC11)."""
    dataset_dir = Path(root) / dataset_id
    meta = read_dictionary(dataset_dir)
    if meta.get("dataset_id", dataset_id) != dataset_id:
        raise ValueError(f"dictionary.json declara dataset_id={meta.get('dataset_id')!r} mas está em {dataset_dir.name!r}.")
    dictionary = DataDictionary.from_dict(meta)
    frame, files = read_raw_frame(dataset_dir, meta, verify=verify)
    if meta["target"].get("indicators"):
        frame = _join_indicator_target(frame, meta["target"])
    if meta["target"].get("map"):
        frame = _map_target(frame, meta["target"])
    declared = {f.name for f in dictionary.features} | set(dictionary.drop) | {dictionary.target}
    undeclared = [c for c in frame.columns if c not in declared]
    if undeclared:
        raise ValueError(f"colunas nos dados sem declaração no dicionário (atributo, alvo ou drop): {undeclared[:10]}")
    n_raw = int(len(frame))
    frame = frame.drop(columns=[c for c in dictionary.drop if c in frame.columns])
    target_tokens = frame[dictionary.target].map(lambda v: str(v).strip())
    na_target = target_tokens.isin(set(dictionary.na_tokens)) | (target_tokens == "")
    frame = frame[~na_target.to_numpy()].reset_index(drop=True)
    frame, ec7 = deduplicate(frame, dictionary)
    na = set(dictionary.na_tokens)
    miss = {f.name: float(frame[f.name].map(lambda v: str(v).strip() in na).mean()) for f in dictionary.features}
    enc = encode(frame, dictionary)
    y, classes = encode_target(frame[dictionary.target].tolist(), dictionary)
    counts = {c: int(n) for c, n in zip(classes, np.bincount(y, minlength=len(classes)))}
    audit = {"dataset_id": dataset_id, "source": meta.get("source", {}), "files": files, "rows_raw": n_raw,
             "rows_target_missing_removed": int(na_target.sum()), "rows_final": int(len(frame)),
             "EC5_dropped_columns": list(dictionary.drop), "EC6_missing_fraction_per_attribute": {k: round(v, 6) for k, v in miss.items() if v > 0},
             "EC6_ok": bool(all(v <= EC6_MAX_MISSING_PER_ATTRIBUTE for v in miss.values())), "EC7": ec7,
             "EC11": {**enc.audit, "n_attributes": len(dictionary.features), "n_encoded_columns": len(enc.feature_names)},
             "class_counts": counts, "dictionary_sha256": sha256_file(dataset_dir / DICTIONARY_FILE)}
    return {"X": enc.X, "y": y, "feature_names": enc.feature_names, "target": dictionary.target, "classes": classes,
            "origins": enc.origins, "dictionary": dictionary, "audit": audit}


def _spec_for(dataset_id: str, root: Path) -> "ds_mod.DatasetSpec":
    def loader():
        out = load_confirm(dataset_id, root)
        return out["X"], out["y"], out["feature_names"], out["target"], out["classes"]

    def groups(_names):                 # grupos esperados vêm da ontologia (Doc. 9), não de uma tabela no código
        return {}

    version = "sha256:" + sha256_file(Path(root) / dataset_id / DICTIONARY_FILE)[:16]
    return ds_mod.DatasetSpec(dataset_id, CONFIRM_KIND, f"data/confirm/{dataset_id} (dictionary.json + raw/)", version, loader, dataset_id, groups,
                              None, ranking_eligible=False)


def discover(root: Path = CONFIRM_DIR) -> List[str]:
    """Ids com ``dictionary.json`` em ``data/confirm/`` (ordem alfabética, sem lógica por nome)."""
    root = Path(root)
    return sorted(p.parent.name for p in root.glob(f"*/{DICTIONARY_FILE}")) if root.exists() else []


def register(root: Path = CONFIRM_DIR) -> List[str]:
    """Regista no ``REGISTRY`` os datasets CONFIRM presentes (não toca nos DEV nem altera o manifesto)."""
    ids = discover(root)
    for dataset_id in ids:
        if dataset_id in ds_mod.REGISTRY and ds_mod.REGISTRY[dataset_id].kind != CONFIRM_KIND:
            raise ValueError(f"{dataset_id!r} já existe no registo como dataset {ds_mod.REGISTRY[dataset_id].kind}.")
        ds_mod.REGISTRY[dataset_id] = _spec_for(dataset_id, root)
    return ids


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Carrega e audita datasets CONFIRM (sem treinar modelos).")
    ap.add_argument("--ids", nargs="*", default=None, help="por omissão: todos os presentes em data/confirm/")
    ap.add_argument("--root", default=str(CONFIRM_DIR))
    ap.add_argument("--out", default=None, help="pasta para <id>_load_audit.json")
    a = ap.parse_args()
    ids = a.ids or discover(Path(a.root))
    for dataset_id in ids:
        out = load_confirm(dataset_id, Path(a.root))
        audit = out["audit"]
        print(f"{dataset_id}: {audit['rows_final']} linhas × {len(out['feature_names'])} colunas codificadas, classes {audit['class_counts']}, "
              f"EC6_ok={audit['EC6_ok']}, EC7={audit['EC7']}")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"{dataset_id}_load_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
