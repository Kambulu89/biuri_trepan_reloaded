"""Repete os testes de GUI num processo novo de cada vez, com a sonda ligada."""
import glob
import re
import subprocess
import sys
import time

fix = sys.argv[2]
if fix in ("barra", "ambas"):
    q = "gui/biuri_app_complete.py"
    t = open(q, encoding="utf-8").read()
    assert t.count("bar = self.statusBar()\n") == 1
    t = t.replace("bar = self.statusBar()\n", "from PyQt6.QtWidgets import QStatusBar\n        bar = QStatusBar(self)\n        self.setStatusBar(bar)\n")
    open(q, "w", encoding="utf-8").write(t)
if fix in ("testes", "ambas"):
    open("tests/conftest.py", "w", encoding="utf-8").write(open("diag/conftest_fix.py", encoding="utf-8").read())
files = sorted(f.replace("\\", "/") for f in glob.glob("tests/*.py") if "BiuriApp" in open(f, encoding="utf-8").read())
t0, bad, n = time.time(), 0, 0
while time.time() - t0 < float(sys.argv[1]):
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "pytest", "-q", "-s", "-x", "-p", "diag.probe", *files], capture_output=True, text=True, errors="replace")
    n += 1
    print("volta", n, "saida", hex(r.returncode & 0xFFFFFFFF), "%.0fs" % (time.time() - t0), re.findall(r"IMPOSTOR.*|FANTASMA.*", r.stdout), flush=True)
    if r.returncode:
        bad += 1
        print(r.stdout[-1500:], r.stderr[-4500:])
        print("ULTIMO COMPONENTE", open("diag_last.json", "rb").read().strip().decode(errors="replace"), flush=True)
raise SystemExit(1 if bad else 0)
