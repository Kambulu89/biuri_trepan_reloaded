"""Diagnóstico (só neste ramo): regista em disco o componente que está a ser lido, para se saber qual rebenta."""
import atexit
import gc
import json
import os
import sys

from PyQt6 import sip
from PyQt6.QtWidgets import QWidget

import gui.language_switch as L

LAST = os.path.abspath("diag_last.json")
fd = os.open(LAST, os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0))
state = {"window": 0, "gc_in_apply": 0, "gc_since_widget": False, "inside": False, "vanished": []}


def note(**kw):
    os.lseek(fd, 0, 0)
    os.write(fd, json.dumps(kw, default=str).encode().ljust(4000))


def on_gc(phase, info):
    if state["inside"] and phase == "stop":
        state["gc_in_apply"] += 1
        state["gc_since_widget"] = True


gc.callbacks.append(on_gc)
original = L.ScreenTranslator._widget


def apply(self, root, protected=(), skip=()):
    skip = set(map(id, skip))
    state.update(window=state["window"] + 1, gc_in_apply=0, gc_since_widget=False)
    names = {id(v): k for k, v in vars(root).items() if isinstance(v, QWidget)}
    ws = [root, *root.findChildren(QWidget)]
    addr = [sip.unwrapinstance(w) for w in ws]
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
             vanished=state["vanished"][-1:], garbage_windows=sum(type(o).__name__ == "BiuriApp" for o in gc.get_objects()) if i == 0 else None)
        if id(w) not in skip:
            original(self, w, protected)
    state["inside"] = False


L.ScreenTranslator.apply = apply
atexit.register(lambda: print("PROBE janelas", state["window"], "desaparecidos", state["vanished"][:5], flush=True))
