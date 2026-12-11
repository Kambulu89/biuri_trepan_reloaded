# Testes da GUI em Linux (sem ecrã)

Resolve o item C5 / P18 da auditoria (`docs/auditoria_missao_master/PLANO_CORRECCAO.md`). Para instalar e usar a aplicação no Windows, ver
`docs/INSTALACAO_WINDOWS.md`.

## Sintoma

Os testes que importam o PyQt6 falham logo na coleção, antes de correr:

```
ImportError: libEGL.so.1: cannot open shared object file: No such file or directory
```

O PyQt6 instalado pelo `pip` traz o Qt, mas não as bibliotecas gráficas do sistema que o Qt carrega.

## Passos (Ubuntu 24.04, executados em 2026-12-11)

1. Bibliotecas do sistema:

```bash
sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3
```

2. Ambiente Python com as dependências de teste (inclui GUI e OWL):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-test.txt
```

3. Correr os testes com a plataforma Qt sem ecrã, a mesma que a CI Windows usa:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q tests/test_gui_audit_integration.py
```

## O que foi verificado

Num contentor Ubuntu 24.04 com Python 3.13: sem o passo 1, `tests/test_gui_audit_integration.py` falhou na coleção com o erro acima; depois do passo 1,
passou (13 testes), e `tests/test_gui*.py` com `tests/test_result_presenter.py` e `tests/test_result_builder_app.py` passaram (127 testes).
Os cinco pacotes foram instalados juntos; o que faltava no erro era o `libegl1`. Não foi testado noutras distribuições (os nomes dos pacotes podem mudar)
nem com um servidor gráfico real. Para os testes de ontologia com reasoner (HermiT) é preciso Java (`java -version`).
