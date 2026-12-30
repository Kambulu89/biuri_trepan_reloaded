"""Ponto de entrada do executável. ``--smoke-test FICHEIRO`` percorre a aplicação sem mostrar nada e escreve o resultado em JSON."""
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def prepare() -> None:
    multiprocessing.freeze_support()
    if not getattr(sys, "frozen", False):
        sys.path.insert(0, str(ROOT))
    for name in ("stdout", "stderr"):                  # um programa de janela não tem consola no Windows
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    commit = ROOT / "build_commit.txt"
    if commit.is_file():
        os.environ.setdefault("BIURI_COMMIT", commit.read_text(encoding="utf-8").strip())
    from core.numeric_env import pin_numeric_threads
    pin_numeric_threads()                              # antes de o numpy ser carregado


if __name__ == "__main__":
    prepare()
    if sys.argv[1:2] == ["--smoke-test"]:
        import smoke_test
        sys.exit(smoke_test.main(sys.argv[2]))
    from gui.biuri_app_complete import main
    main()
