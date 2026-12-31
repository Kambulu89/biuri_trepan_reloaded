"""Repete os testes de GUI num processo novo de cada vez, com a sonda ligada."""
import glob
import re
import subprocess
import sys
import time

files = sorted(f.replace("\\", "/") for f in glob.glob("tests/*.py") if "BiuriApp" in open(f, encoding="utf-8").read())
t0, bad, n = time.time(), 0, 0
while time.time() - t0 < float(sys.argv[1]):
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "pytest", "-q", "-x", "-p", "diag.probe", *files], capture_output=True, text=True, errors="replace")
    n += 1
    print("volta", n, "saida", hex(r.returncode & 0xFFFFFFFF), "%.0fs" % (time.time() - t0), re.findall(r"PROBE.*", r.stdout), flush=True)
    if r.returncode:
        bad += 1
        print(r.stdout[-1500:], r.stderr[-4500:])
        print("ULTIMO COMPONENTE", open("diag_last.json", "rb").read().strip().decode(errors="replace"), flush=True)
raise SystemExit(1 if bad else 0)
