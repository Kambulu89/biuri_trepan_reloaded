# Guia: executar a Fase 3f (pré-registo v2.1) fora do contentor da sessão

Snapshot congelado: commit **`3f80befe34be19545f6352c30cd5bb0c12aad7b6`** (ramo `claude/reloaded-v2-fase3a`). A fila é **retomável**: um `unit_*.json` concluído nunca se repete, por isso pode parar e retomar à vontade.
Razão: o contentor da sessão reinicia ao fim de ~5–10 min de inatividade, menos do que uma unidade (≈ 20–45 min). Estimativa (pilotos 9001, não medida na matriz): Vaga 1 ≈ 1 dia com 4 workers; as 3 vagas ≈ 2 dias. Máquina recomendada: ≥ 4 núcleos, ≥ 16 GB RAM, Linux, Python 3.11, Java (HermiT/Owlready2).

## 1. Clonar e fixar o snapshot
```bash
git clone https://github.com/kambulu89/biuri_trepan_reloaded.git && cd biuri_trepan_reloaded
git checkout 3f80befe34be19545f6352c30cd5bb0c12aad7b6
git checkout -b exec/3f-v21-vaga1   # ramo local só para os resultados
```
## 2. Ambiente e verificação dos hashes congelados
```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-runtime.txt -r requirements-gui.txt -r requirements-owl.txt -r requirements-test.txt
python - <<'PY'
import json, hashlib
j = json.load(open("validation/benchmark/RELOADED_PREREGISTRATION_3F_v2_1.json"))
bad = [f for f, h in j["file_sha256"].items() if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
print(j["status"], "ficheiros:", len(j["file_sha256"]), "divergentes:", bad)   # tem de dar FROZEN 46 []
PY
```
## 3. Lançar a fila (Vaga 1; depois 2 e 3), em segundo plano
```bash
mkdir -p results/confirmatory_3f/wave1
cd validation/benchmark
nohup python reloaded_v2_wave_queue.py 1 ../../results/confirmatory_3f/wave1 4 >> ../../results/confirmatory_3f/wave1/queue.stdout 2>&1 &
cd ../..
# depois de a Vaga 1 terminar (mesmo procedimento): ... wave_queue.py 2 .../wave2 4   e   ... 3 .../wave3 4
```
Se a máquina reiniciar, repetir só este passo (retoma). Não alterar nenhum ficheiro versionado.
## 4. Guardar o trabalho concluído ao longo do tempo (commit/push a cada unidade)
```bash
while pgrep -f reloaded_v2_wave_queue.py >/dev/null; do
  sleep 300
  git add -f results/confirmatory_3f/wave*/unit_*.json results/confirmatory_3f/wave*/queue_wave*.jsonl results/confirmatory_3f/wave*/share/*/*.pkl 2>/dev/null
  git diff --cached --quiet || { git commit -q -m "Resultados 3f v2.1 (execução externa)"; git push -q origin HEAD:refs/heads/exec/3f-v21-vaga1; }
done
```
(`work/` e `*.lock` ficam de fora: estão no `.gitignore`.)
## 5. Devolver os resultados ao branch para a análise final
```bash
git push origin HEAD:refs/heads/exec/3f-v21-vaga1   # push final
```
Diz-me que o ramo `exec/3f-v21-vaga1` está pronto: faço o merge **só da pasta `results/confirmatory_3f/`** no ramo `claude/reloaded-v2-fase3a`, verifico a contagem (150 / 102 / 20 unidades) e produzo a tabela agregada. Se preferires GitHub Actions: um *job* tem limite de 6 h e poucos núcleos, pelo que exigiria dividir a fila em fatias por (dataset, semente); não está implementado.
