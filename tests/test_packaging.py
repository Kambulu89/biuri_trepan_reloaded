"""Empacotamento: o ponto de entrada passa a prova a partir do código. O executável prova-se em ``windows-package.yml``."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_launcher_smoke_test_from_source(tmp_path):
    out = tmp_path / "r.json"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg", PYTHONUTF8="1")
    done = subprocess.run([sys.executable, str(ROOT / "packaging" / "launcher.py"), "--smoke-test", str(out)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert done.returncode == 0 and result["ok"], result
    assert {"janela", "treino", "sessao", "exportar", "relatorio", "arvore", "java"} <= set(result["steps"])


def test_the_folder_never_hides_the_library_with_the_same_name():
    assert not (ROOT / "packaging" / "__init__.py").exists()
    code = "import sys; sys.path.insert(0, sys.argv[1]); import packaging.version as v; print(v.__file__)"
    out = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "site-packages" in out


def test_script_reads_as_utf8_in_windows_powershell():
    assert (ROOT / "packaging" / "build_windows.ps1").read_bytes().startswith(b"\xef\xbb\xbf")
