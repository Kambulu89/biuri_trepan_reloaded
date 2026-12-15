# Ablação v3.1 — brutos DEV (20 unidades)

- Pré-registo: `docs/v3_nextgen/PREREGISTO_ABLACAO_V31.md` (aprovado, PR #49).
- Código: `main` @ `9928c05` (worktree isolada), executor `validation.benchmark.run_v31`.
- Unidades: iris, wine, breast_cancer, digits × sementes 42, 7, 123, 2024, 11 (`units.txt`); 4 processos paralelos,
  fila dinâmica com os `digits` primeiro; 1 thread BLAS por processo (`run_one.sh`).
- Execução: 2026-12-14 18:50–22:30 UTC; 20/20 com exit 0 (`progresso.log`, `logs/`).
- `raw/` é imutável. `REPORT_V31.md` reconstrói-se só dele:
  `python -m validation.benchmark.report_v31 --raw docs/evidence/v31_ablacao --out REPORT_V31.md`
  (o argumento é a pasta que contém `raw/`). Reconstrução verificada idêntica byte a byte.
- Estado: `observed_only` (DEV); sem valor confirmatório.
