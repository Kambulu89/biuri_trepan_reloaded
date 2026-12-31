"""Uma só ``QApplication`` por processo de testes, como no programa.

Cada módulo guardava a sua e largava-a no fim. Destruir uma ``QApplication`` com janelas por limpar e criar outra deixa objetos PyQt a
apontar para memória libertada (na CI de Windows: «access violation» intermitente ao abrir a janela seguinte).
"""
import sys

_app = None


def _keep_the_application():
    global _app
    widgets = sys.modules.get("PyQt6.QtWidgets")                   # sem Qt instalado, ou em testes sem interface, não faz nada
    if _app is None and widgets is not None:
        _app = widgets.QApplication.instance()


def pytest_fixture_setup(fixturedef, request):
    _keep_the_application()


def pytest_runtest_teardown(item, nextitem):
    _keep_the_application()
