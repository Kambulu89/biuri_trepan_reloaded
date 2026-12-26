# Congelamento da Fase 4.4

O pré-registo (`PREREGISTO_V4_44.md`) e o código não mudam a partir daqui. Provas, desvios e emendas registam-se neste ficheiro, com data.

## Família P — congelada em 2026-12-26
- Ficheiro: `CONGELAMENTO_V4_44_P.json`; hash gravado em cada unidade: `ed1328514865c1ec5841f6bf9b71aa351fa9f84fa5d9a1d61bcd1b4a00c9afe2`.
- Código e documento: commit `dbe8444`. **Nenhuma unidade confirmatória correu e nenhum modelo foi treinado com estes datasets.**

| Verificação | Resultado |
|---|---|
| Suíte completa local (216 ficheiros) | 2353 passaram, 40 saltados, 0 falhas; feita em `1dec12f`, que só difere de `dbe8444` na redação do pré-registo |
| CI em `dbe8444` | Windows (Python 3.11 e 3.12) e agnosticismo verdes |
| `base_v4` ≡ `g3a_l` da 4.2 (iris, wine, breast_cancer; sementes 42 e 7) | 6 de 6 iguais: previsões, oráculo, baselines e tamanho da árvore |
| Carregamento dos 12 datasets pelo executor, sem modelos | 12 de 12 |

- O lançamento só acontece com ordem expressa do utilizador. Até a família S estar congelada, só se leem tempos, RAM e falhas (D44-d); o relatório de P recusa-se a abrir.

## Família S — por congelar
Faltam as 12 ontologias (`validation/benchmark/ontologies/<id>.owl`) e a declaração do autor de cada uma.

## Desvios e emendas
Nenhum.
