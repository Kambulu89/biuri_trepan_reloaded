import faulthandler
import gc
import subprocess
import sys
import time

faulthandler.enable(all_threads=True)
mode, seconds = sys.argv[1], float(sys.argv[2])
t0 = time.time()
if mode == "fresh":                                 # o caso do utilizador: um processo novo, uma janela
    bad = n = 0
    while time.time() - t0 < seconds:
        r = subprocess.run([sys.executable, __file__, "one", "0"], capture_output=True, text=True, errors="replace")
        n += 1
        if r.returncode:
            bad += 1
            print("PROCESSO", n, "saida", hex(r.returncode & 0xFFFFFFFF), r.stderr[-1500:], flush=True)
    print("processos novos", n, "falhas", bad)
    raise SystemExit(1 if bad else 0)
sys.path.insert(0, ".")
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication
app = QApplication([])
if mode != "one":
    import diag.probe as P
from gui.biuri_app_complete import BiuriApp
if mode == "gc":
    gc.set_threshold(20, 5, 5)
if mode == "one":
    w = BiuriApp()
    w.show()
    app.processEvents()
    raise SystemExit(0)
while time.time() - t0 < seconds:
    w = BiuriApp()
    if mode in ("close", "events"):
        w.close()
    if mode == "events":
        w.deleteLater()
        del w
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
print(mode, "janelas", P.state["window"], "sem falha")
