#!/bin/bash
# Só para um contentor novo: cria o ambiente e volta a obter os ZIP da UCI, sempre conferidos pelo SHA-256 dos dicionários congelados.
#   git clone --branch results/v4-44 <repo> <pasta>; bash <pasta>/results/v4_44/exec/preparar.sh
set -e
cd "$(dirname "$0")/../../.."
[ -x ../venv/bin/python ] || { python3.13 -m venv ../venv; ../venv/bin/pip install -q -r results/v4_44/exec/versoes.txt; }
../venv/bin/python -I - "$PWD" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
for p in sorted((Path(sys.argv[1]) / "data" / "confirm").glob("*/dictionary.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    url = d["source"]["url"].replace("/dataset/", "/static/public/") + ".zip"
    for path, sha in {(f["path"], f["sha256"]) for f in d["files"]}:
        z = p.parent / path
        if not z.exists():
            z.parent.mkdir(exist_ok=True)
            subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(z), url], check=True)
        if hashlib.sha256(z.read_bytes()).hexdigest() != sha:
            sys.exit(f"{z}: SHA-256 diferente do congelado")
print("dados conferidos")
PY
