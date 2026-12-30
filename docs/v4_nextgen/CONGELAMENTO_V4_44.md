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

- **Campanha P (lançada por ordem do utilizador):** 120 de 120 unidades, 0 falhas, de 2026-12-26 16:05 a 2026-12-27 00:29 UTC. Brutos no ramo `results/v4-44`. Até ao congelamento de S só se leram tempos, RAM e falhas.

## Família S — congelada em 2026-12-29
- Ficheiro: `CONGELAMENTO_V4_44_S.json` (339 ficheiros, 12 OWL); hash gravado em cada unidade: `078d8391fb968def6692c5e024b9e3106ff4cadf1f6052be11be0e6afd7d6862`. O congelamento de P continua intacto.
- Ontologias: commit `4be4f77`; folhas de conhecimento, validação e revisão em `ontologias_v4_44/`. 50 grupos, todos com 2 ou mais atributos.
- **Aprovação:** o utilizador reviu os grupos, pediu a revisão de `steel_plates_faults` (ronda 1) e aprovou o congelamento com a condição de a suíte e a CI estarem verdes.

| Verificação (em `4be4f77`) | Resultado |
|---|---|
| HermiT, *quality gate*, grupos iguais aos da folha, sem instâncias, limiares ou nomes do alvo | 12 de 12 |
| Suíte completa local (216 ficheiros) | 2353 passaram, 40 saltados, 0 falhas |
| CI | Windows (Python 3.11 e 3.12) e agnosticismo verdes |

**Autoria, igual para as 12:** Claude (assistente), a pedido do utilizador; revisor: o utilizador.
- Os conceitos vêm só da documentação publicada na UCI. O autor não viu métricas, previsões nem árvores da 4.4.
- **A autoria não é independente nem totalmente cega.** O autor desenvolveu o método, leu cabeçalhos e valores dos ficheiros para escrever os dicionários, e não se exclui conhecimento geral sobre estes datasets públicos.
- `steel_plates_faults` não tem definições publicadas: os grupos vêm só dos nomes. `car_evaluation` tem a classe gerada pela mesma hierarquia que a OWL descreve.
- No momento do congelamento, nenhuma unidade S tinha corrido.

- **Campanha S (lançada por ordem do utilizador):** 120 de 120 unidades, 0 falhas, de 2026-12-29 05:35 a 15:12 UTC. Brutos e registo no ramo `results/v4-44`; hashes dos ficheiros conferidos e os dois congelamentos intactos.
- **Interrupções:** o contentor reiniciou duas vezes (cerca das 05:49 e das 06:21 UTC) e a fila retomou das unidades já feitas. Um bloqueio do git deixado por um desses desligamentos atrasou o commit de duas unidades de `banknote_authentication`, cujos hashes foram conferidos antes de as gravar; por isso o registo tem 118 linhas de conclusão e não 120.
- Só se leram tempos, RAM e falhas. Os relatórios de P e de S continuam por abrir, à espera de ordem do utilizador.

## Relatórios — abertos em 2026-12-30, por ordem do utilizador
- P1 suportada; P2 não suportada; S1 suportada; S2 não suportada; S3 não testada. A base v4 supera o TREPAN Original; a superioridade sobre o C4.5 e o ganho da ontologia não ficaram demonstrados.
- Relatórios, leitura e recálculo independente em `results/v4_44/`, no ramo `results/v4-44`.

## Desvios e emendas
Nenhum.
