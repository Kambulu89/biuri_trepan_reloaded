# Retomar a campanha 4.1-b no Windows (plano de contingência)

**Usar só se a campanha em curso parar.** O script recusa arrancar se `results/v4-41b` recebeu um commit há menos de 180 min.
As unidades concluídas nunca se repetem. Precisa de Git, Python 3.11 ou 3.12 de 64 bits, Java 17 (HermiT) e ≥ 8 GB de RAM livres.

## 1. Preparar (uma vez), em PowerShell
```powershell
cd $HOME
git clone -c core.autocrlf=false -b results/v4-41b https://github.com/Kambulu89/biuri_trepan_reloaded.git biuri_41b
cd biuri_41b
git fetch origin docs/p3-v2-preregisto
git worktree add --detach ..\biuri_41b_tools origin/docs/p3-v2-preregisto
py -3.11 -m venv ..\biuri_41b_venv
..\biuri_41b_venv\Scripts\Activate.ps1
pip install -r requirements-runtime.txt -r requirements-owl.txt
$env:PYTHONUTF8 = "1"
$S = "..\biuri_41b_tools\validation\benchmark\resume_v4_41b.py"
```
`core.autocrlf=false` é obrigatório: com conversão de fins de linha, os SHA-256 dos brutos deixam de bater certo.

## 2. Verificar a máquina (≈ 1–2 min; não escreve no repositório)
```powershell
python $S --check
```
Só avançar com **`IDÊNTICA à gravada`**. Se der `DIFERENTE`, parar: o Windows produziria números diferentes dos das unidades já feitas.

## 3. Ver o que falta e correr
```powershell
python $S --status
powercfg /change standby-timeout-ac 0
python $S --run --jobs 4
```
- No máximo 1 `digits` em simultâneo; começa por elas, porque são as que mais demoram (≈ 85 min cada).
- Commit e push por unidade. Se a máquina parar, repetir o passo 1 a partir de `Activate.ps1` (na pasta `biuri_41b`) e depois `--run`.
- Se a paragem foi há menos de 180 min e há a certeza de que mais ninguém está a correr: `python $S --run --jobs 4 --force`.

## O que foi testado
Em Linux, com um remoto falso: guarda de concorrência, retoma, 3 unidades iris com commit e push (previsões idênticas às originais),
integridade final. **Não foi testado em Windows**; é para isso que serve o passo 2.
