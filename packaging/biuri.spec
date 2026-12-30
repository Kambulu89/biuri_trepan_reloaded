# -*- mode: python ; coding: utf-8 -*-
# Pasta autónoma ``dist/BIURI`` com ``BIURI.exe``. Usa-se com packaging/build_windows.ps1.
import os
import subprocess
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).parent
work = Path(workpath)
work.mkdir(parents=True, exist_ok=True)
try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
except (OSError, subprocess.CalledProcessError):
    commit = "unknown"
(work / "build_commit.txt").write_text(commit, encoding="utf-8")

datas = [(str(root / "pyproject.toml"), "."), (str(work / "build_commit.txt"), ".")]
for package in ("core", "gui"):                          # ficheiros de dados que o código lê ao lado dos módulos
    datas += [(str(p), str(p.parent.relative_to(root))) for p in (root / package).rglob("*")
              if p.is_file() and p.suffix in {".json", ".png", ".svg", ".ico", ".qss"}]
datas += collect_data_files("owlready2", excludes=["pymedtermino2/**"])      # inclui os .jar do HermiT
datas += collect_data_files("dtreeviz")

os.chdir(root)
hidden = collect_submodules("core") + collect_submodules("gui") + ["smoke_test", "owlready2.reasoning"] + \
    collect_submodules("counterfactuals", filter=lambda name: ".experimentos" not in name)

a = Analysis([str(root / "packaging" / "launcher.py")], pathex=[str(root), str(root / "packaging")], datas=datas, hiddenimports=hidden,
             excludes=["tensorflow", "torch", "tkinter", "pytest", "IPython", "notebook", "PyQt5", "PySide2", "PySide6", "validation", "tests"])
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="BIURI", console=False, upx=False)
COLLECT(exe, a.binaries, a.datas, name="BIURI", upx=False)
