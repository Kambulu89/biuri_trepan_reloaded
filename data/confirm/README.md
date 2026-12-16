# Datasets CONFIRM (fase confirmatória)

Cada dataset vive em `data/confirm/<id>/` e é **só dados e metadados**; nenhum código muda ao acrescentar um dataset.

```
data/confirm/<id>/
  dictionary.json        # metadados, declarados ANTES de qualquer resultado (ver modelo abaixo)
  raw/                   # ficheiros tal como descarregados da UCI (.zip, .data, .csv, ...)
```

A ontologia OWL do dataset, escrita sem ver resultados e congelada por hash (Doc. 9), fica em
`validation/benchmark/ontologies/<id>.owl`, como nos restantes datasets.

## Como carregar e auditar (sem treinar modelos)
```
python -m validation.confirm.loader --ids <id> --out docs/b1b4/confirm
```
O comando imprime as linhas e colunas codificadas, as classes, EC6 e EC7, e grava `<id>_load_audit.json`. Para os registar no `REGISTRY`
(usado pelos executores), chama-se `validation.confirm.loader.register()`.

## Pipeline (determinístico, sem estatísticas aprendidas — EC11)
1. Lê os ficheiros declarados em `files`: CSV/TSV, dentro ou fora de ZIP. Vários ficheiros (p.ex. treino e teste da UCI) são concatenados
   pela ordem declarada.
2. Verifica o `sha256` de cada ficheiro (se diferir → erro).
3. Remove as colunas `drop` (EC5: fugas documentadas; identificadores).
4. Retira as linhas com o alvo em falta (o alvo nunca é imputado).
5. EC7: remove os duplicados exatos (atributos + alvo, depois do `drop`); conta e mantém os grupos com rótulos diferentes.
6. EC6: fração de faltas por atributo (limite 30 %, reportado em `EC6_ok`).
7. EC11: codificação pelo dicionário (`core/ec11_encoding.py`):
   - `numeric`: o valor;
   - `binary`: uma coluna 0/1;
   - `nominal`: one-hot `<atributo>__<nível>` com o vocabulário declarado;
   - `ordinal`: o índice na ordem declarada;
   - atributos com `"missing": true`: valor constante (`fill`; 0 por omissão, −1 nos ordinais) mais a coluna `<atributo>__missing`.

   Um nível não declarado, uma falta não declarada ou uma coluna sem declaração dão **erro** (nunca se adivinha).

## Modelo de `dictionary.json`
```json
{
  "dataset_id": "<id igual ao nome da pasta>",
  "source": {"uci_id": 0, "doi": "10.24432/...", "license": "CC BY 4.0", "url": "https://archive.ics.uci.edu/dataset/...",
             "downloaded": "AAAA-MM-DD"},
  "files": [{"path": "raw/<pacote>.zip", "member": "<ficheiro dentro do zip>", "sha256": "<sha256 do ficheiro em raw/>"}],
  "format": {"delimiter": ",", "header": false, "columns": ["atributo_1", "atributo_2", "classe"], "encoding": "utf-8", "skip_rows": 0},
  "target": {"name": "classe", "classes": ["classe_a", "classe_b"]},
  "drop": [{"name": "duration", "reason": "EC5: fuga documentada no dicionário UCI"}],
  "na_tokens": ["?", ""],
  "features": [
    {"name": "atributo_1", "kind": "numeric"},
    {"name": "atributo_2", "kind": "nominal", "levels": ["x", "y", "z"], "missing": true}
  ]
}
```
- `kind`: `numeric` | `binary` (2 níveis; 1 = o segundo) | `nominal` | `ordinal` (níveis pela ordem).
- `levels` e `classes` vêm do **dicionário de dados publicado** (não dos dados).
- O `sha256` obtém-se com `python -c "from validation.confirm.loader import sha256_file as h; print(h('data/confirm/<id>/raw/<f>'))"`.
