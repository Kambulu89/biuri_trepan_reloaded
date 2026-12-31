"""TEMPORÁRIO: regista, antes de cada acesso, que widget o ScreenTranslator vai tocar (tipo Python, endereço, posse, pai)."""
import gc
import os

LOG = open(os.environ.get("WHICH_LOG", "which.log"), "w", buffering=1)
state = {"done": False, "test": "?", "n": 0}


def pytest_runtest_logstart(nodeid, location):
    state["test"] = nodeid
    LOG.write(f"TEST {nodeid}\n")


def _gc(phase, info):
    LOG.write(f"GC {phase} gen={info['generation']} {'' if phase == 'start' else info['collected']}\n")


def pytest_collection_finish(session):
    from PyQt6 import sip
    from gui import language_switch as L
    gc.callbacks.append(_gc)
    orig_widget, orig_apply = L.ScreenTranslator._widget, L.ScreenTranslator.apply

    def apply(self, root, protected=(), skip=()):
        kids = root.findChildren(L.QWidget)
        LOG.write(f"APPLY root={sip.unwrapinstance(root):#x} n={len(kids)}\n")
        for i, w in enumerate(kids):
            LOG.write(f"  LIST {i} {type(w).__module__}.{type(w).__name__} {sip.unwrapinstance(w):#x} pyowned={sip.ispyowned(w)} pycreated={sip.ispycreated(w)}\n")
        del kids
        state["n"] = 0
        return orig_apply(self, root, protected, skip)

    def widget(self, w, protected):
        LOG.write(f"  VISIT {state['n']} {type(w).__name__} {sip.unwrapinstance(w):#x} pyowned={sip.ispyowned(w)} pycreated={sip.ispycreated(w)}\n")
        state["n"] += 1
        return orig_widget(self, w, protected)

    L.ScreenTranslator.apply, L.ScreenTranslator._widget = apply, widget
