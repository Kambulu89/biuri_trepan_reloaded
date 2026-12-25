# Campanha 4.2: notas de execução

O pré-registo (`docs/v4_nextgen/PREREGISTO_V4_42.md`) e o código estão congelados em `PREREGISTO_V4_42.sha256` e não mudaram. Commit de partida: `445fd86`.

## Nota operacional (decisão do utilizador, 2026-12-24, antes de qualquer execução contada)
- **Teto de tempo: 48 h**, em vez das 24 h da §8.3, contadas desde o primeiro arranque e incluindo eventuais paragens. O limite de 4 GB por processo mantém-se.
- **Escalonamento:** uma unidade `digits` de cada vez, desde o arranque; as outras 3 vagas seguem a ordem F1, F2 e resto de F3 (`--heavy-first`).
- Não muda nenhuma semente, configuração, braço, hipótese ou critério. Tudo corre numa só máquina, sem análises intermédias.

## Execução
- `V42_PYTHON=<python> V42_TRAILER=<linhas> bash results/v4_42/exec/start.sh` lança ou retoma. Cada unidade concluída fica num commit e é enviada.
- Versões instaladas: `exec/versoes.txt`. Registo de tempos: `campaign.log`.
