# Ablação v3.2 — brutos DEV (20 unidades)

- Pré-registo: `docs/v3_nextgen/PREREGISTO_ABLACAO_V32.md` (aprovado; ramo `docs/v32-desenho`, PR #52).
- Código: `feat/v3.2-fronteira` @ `e167e1a` (worktree isolada; PR #53), executor `validation.benchmark.run_v32`.
- Unidades: iris, wine, breast_cancer, digits × sementes 42, 7, 123, 2024, 11 (`units.txt`); 4 processos paralelos,
  fila dinâmica com os `digits` primeiro; 1 thread BLAS por processo (`run_one.sh`).
- Execução: 2026-12-15 10:44–15:39 UTC; 20/20 com exit 0 (`progresso.log`, `logs/`).
- `raw/` é imutável. `REPORT_V32.md` reconstrói-se só dele (com o código de `e167e1a`):
  `python -m validation.benchmark.report_v32 --raw docs/evidence/v32_ablacao --out REPORT_V32.md`
  (o argumento é a pasta que contém `raw/`). Reconstrução verificada idêntica byte a byte.
- Estado: `observed_only` (DEV); sem valor confirmatório.
