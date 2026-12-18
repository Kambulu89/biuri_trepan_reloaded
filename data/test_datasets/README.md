# Datasets de teste e validação DEV

Todos os datasets usados nos testes e na validação DEV, prontos a carregar na GUI («Carregar dados»: o CSV e, quando existir, o OWL da
mesma pasta). Gerados por:

```
python -m validation.benchmark.export_test_datasets
```

O comando só lê os carregadores registados e gera os sintéticos com sementes fixas. Não treina modelos nem altera resultados. O
`MANIFEST.json` regista, para cada ficheiro, o sha256, as linhas, os atributos e as contagens por classe.

| pasta | linhas × atributos | classes | ontologia | papel |
|---|---|---|---|---|
| `iris/` | 150 × 4 | 3 equilibradas | `iris.owl` | DEV (UCI Iris) |
| `wine/` | 178 × 13 | 3 | `wine.owl` | DEV (UCI Wine) |
| `breast_cancer/` | 569 × 30 | 2 (≈ 1,7:1) | `breast_cancer.owl` | DEV (UCI WDBC) |
| `digits/` | 1797 × 64 | 10 | `digits.owl` | DEV (UCI Optical Digits 8×8) |
| `synthetic_binary/` | 260 × 9 | 2 | `synthetic_binary.owl` | sintético controlado |
| `synthetic_3class/` | 260 × 12 | 3 | `synthetic_3class.owl` | sintético controlado |
| `german_credit/` | 1000 × 20 (categórico) | 2 (7:3) | `german_credit.owl` | DEV categórico; **EC1: exposto ⇒ inelegível para o confirmatório** |
| `synthetic_imbalanced_mixed/` | 1200 × 48 (40 num. + 8 nominais) | 2 (**≈ 4:1**) | `synthetic_imbalanced_mixed.owl` (sintética, por atributo) | diagnóstico da poda MDL em desequilíbrio (`docs/v3_nextgen/PROPOSTA_V343_DESEQUILIBRIO.md`) |
| `synthetic_mixed_missing/` | 160 × 3 (com `?`) | 2 | — | teste EC11 com faltas; também em `.arff` com os nominais declarados |

Notas:
- **Ontologias dos datasets registados:** os `.owl` são cópias byte a byte das ontologias congeladas em
  `validation/benchmark/ontologies/`, que continuam a ser as de referência (os sha256 coincidem e estão no `MANIFEST.json`).
- **Valores numéricos:** o CSV guarda-os em representação completa. Lidos com `pandas.read_csv(..., float_precision="round_trip")`, os
  valores são bit a bit iguais aos do carregador; o leitor rápido do pandas pode diferir em 1 ulp.
- **german_credit na GUI:** os atributos `telephone` e `foreign_worker` têm 2 níveis.
  - A codificação EC11 inferida transforma-os numa única coluna binária (`telephone`).
  - A ontologia do registo foi escrita sobre o one-hot de 2 colunas (`telephone__A191`, …), por isso essas 2 colunas ficam sem grupo
    (57 de 59 colunas reconhecidas).
- **Sem ontologia:** o `synthetic_mixed_missing` não traz ontologia. Para o modo AS-TREPAN, que exige OWL, usa outro dataset.
- **Fixtures dos testes:** os testes unitários geram também pequenas fixtures em memória (`make_classification`, etc.). Essas são código
  dos testes, não datasets, e não estão aqui.
