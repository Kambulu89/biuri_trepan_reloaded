"""Diagnóstico (só neste ramo): regista em disco o componente que está a ser lido, para se saber qual rebenta."""
import atexit
import gc
import json
import os
import sys

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QWidget

import gui.language_switch as L

LAST = os.path.abspath("diag_last.json")
fd = os.open(LAST, os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0))
state = {"window": 0, "gc_in_apply": 0, "gc_since_widget": False, "inside": False, "vanished": [], "census": None}


def note(**kw):
    os.lseek(fd, 0, 0)
    os.write(fd, json.dumps(kw, default=str).encode().ljust(4000))


def on_gc(phase, info):
    if state["inside"] and phase == "stop":
        state["gc_in_apply"] += 1
        state["gc_since_widget"] = True


gc.callbacks.append(on_gc)


def census(when):
    """Todos os componentes vivos da aplicação: apagados, ou órfãos de janelas anteriores."""
    ws = QApplication.allWidgets()
    dead = [type(w).__name__ for w in ws if sip.isdeleted(w)]
    wrappers = [o for o in gc.get_objects() if isinstance(o, QWidget)]
    gone = [type(o).__name__ for o in wrappers if sip.isdeleted(o)]
    live = {sip.unwrapinstance(w) for w in ws}
    ghosts = [o for o in wrappers if not sip.isdeleted(o) and sip.unwrapinstance(o) not in live]
    if ghosts and state.get("n_ghosts") != len(ghosts):
        state["n_ghosts"] = len(ghosts)
        for g in ghosts:
            refs = [(type(r).__name__, [str(k) for k, v in r.items() if v is g] if isinstance(r, dict) else repr(r)[:90]) for r in gc.get_referrers(g) if r is not ghosts and r is not wrappers]
            print("FANTASMA janela", state["window"], type(g).__name__, os.environ.get("PYTEST_CURRENT_TEST"), "refs", refs[:8], flush=True)
    tops = sum(type(w).__name__ == "BiuriApp" for w in QApplication.topLevelWidgets())
    state["census"] = {"when": when, "allWidgets": len(ws), "dead_in_allWidgets": dead[:8], "python_wrappers": len(wrappers), "wrappers_deleted": len(gone),
                       "deleted_types": sorted(set(gone))[:12], "windows": tops}


original = L.ScreenTranslator._widget


def apply(self, root, protected=(), skip=()):
    skip = set(map(id, skip))
    census("antes de percorrer")
    state.update(window=state["window"] + 1, gc_in_apply=0, gc_since_widget=False)
    names = {id(v): k for k, v in vars(root).items() if isinstance(v, QWidget)}
    ws = [root, *root.findChildren(QWidget)]
    addr = [sip.unwrapinstance(w) for w in ws]
    from PyQt6.QtCore import QObject
    children = [o for o in root.findChildren(QObject)]
    extra = [i for i, w in enumerate(ws) if type(w).__name__ == "QStatusBar" and w is not root.statusBar()]
    for i in extra:
        note(stage="impostor", window=state["window"], i=i, total=len(ws), address=hex(addr[i]), same_address_as_real_child=[type(c).__name__ for c in children if sip.unwrapinstance(c) == addr[i]])
        print("IMPOSTOR janela", state["window"], i, len(ws), "antes de ler a classe real", flush=True)
        print("IMPOSTOR classe real:", ws[i].metaObject().className(), "isWidgetType", ws[i].isWidgetType(), flush=True)
    state["inside"] = True
    for i, w in enumerate(ws):
        if state["gc_since_widget"]:
            state["gc_since_widget"] = False
            alive = {sip.unwrapinstance(x) for x in root.findChildren(QWidget)} | {addr[0]}
            gone = [(j, type(ws[j]).__name__, names.get(id(ws[j]))) for j, p in enumerate(addr) if p not in alive or sip.isdeleted(ws[j])]
            if gone:
                state["vanished"].append((state["window"], i, gone[:10]))
                print("DESAPARECIDOS", state["window"], i, gone[:10], flush=True)
        note(window=state["window"], i=i, total=len(ws), type=type(w).__name__, name=names.get(id(w)), address=hex(addr[i]), deleted=sip.isdeleted(w),
             pyowned=sip.ispyowned(w), refs=sys.getrefcount(w), gc_in_apply=state["gc_in_apply"], previous=type(ws[i - 1]).__name__ if i else None,
             vanished=state["vanished"][-1:], census=state["census"], garbage_windows=sum(type(o).__name__ == "BiuriApp" for o in gc.get_objects()) if i == 0 else None)
        if id(w) not in skip:
            original(self, w, protected)
    state["inside"] = False


L.ScreenTranslator.apply = apply
atexit.register(lambda: print("PROBE janelas", state["window"], "desaparecidos", state["vanished"][:5], state["census"], flush=True))
