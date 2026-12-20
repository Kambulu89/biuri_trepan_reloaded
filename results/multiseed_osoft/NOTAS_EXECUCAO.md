# Notas da execução (multi-seed η₀ × LL, Parte A)

- 80/80 unidades concluídas (2026-12-20, 07:00–10:30 UTC), commit por unidade com `UNIT_SHA256.json`; integridade verificada no `report`.
- Duas paragens por falta de memória (07:00 e ~07:43). Retoma sem mudanças científicas: um processo novo por unidade
  (`max_tasks_per_child=1`) e no máximo 1 unidade digits em simultâneo (`tools/ms_driver.py`). Unidades já concluídas não foram repetidas
  (retoma por `unit_complete`); nenhuma unidade foi excluída. Pico observado: ~7,3 GB num único processo digits (próprio da unidade).
- `REPORT.md`: gerado só dos brutos pelo executor pré-registado (`eval_multiseed_osoft report`).
- `COMPLEMENTO.md` (`tools/complement.py`): leituras adicionais dos mesmos brutos, não pré-registadas como tabela: A4 por estrato,
  detalhe por dataset real e decisões da porta por seed. Descritivo.

## Reprodução face a execuções anteriores
- wine s42/s7: idêntico a `results/diag_osoft_o2/real.jsonl` (c45, TO, o_soft, o_soft_ll, as_trepan).
- Sintético seed 101 vs `results/oracles_o1o2/secondary.jsonl` (O2): **difere** em 42/60 comparações (incl. MLP). Causa isolada
  (`tools/repro101.py`, n400_r1_k2): o caminho do `secondary` corrido **sem** o ambiente numérico de `validation.benchmark.run`
  reproduz exatamente o `secondary.jsonl` (TO 0,73/0,79; O_soft+LL 0,75/0,83); corrido **com** esse ambiente (BLAS 1 thread, sem AVX-512)
  reproduz exatamente esta campanha (0,71/0,73; 0,78/0,84). A diferença é só de vírgula flutuante, mas desloca resultados em vários pp:
  sensibilidade numérica do pipeline (MLP → oráculo → árvore) a registar; os resultados de uma execução só são comparáveis dentro do mesmo ambiente.
