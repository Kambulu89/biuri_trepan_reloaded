# Executável para Windows

## Usar
1. Obtenha `BIURI-windows.zip`: construa-o (abaixo) ou descarregue-o da CI, em *Actions → Windows package → Artifacts* (guardado 14 dias).
2. Extraia o ZIP para uma pasta sua, por exemplo `Documentos\BIURI`. Evite `Program Files`: a aplicação grava registos e a cache de modelos dentro da própria pasta.
3. Abra `BIURI.exe`. O ficheiro não está assinado, por isso o Windows pode mostrar um aviso na primeira vez.

Não é preciso Python. Os dados não saem do computador.

## Idioma
A lista no canto superior direito muda a interface para português, espanhol, francês ou inglês. A mudança é imediata, também com resultados já no ecrã, e fica guardada para a próxima vez. Durante um cálculo a aplicação pede para esperar.

- Os nomes das colunas, das classes, dos modelos e das métricas não se traduzem, e os números são os mesmos em todos os idiomas.
- Uma sessão guardada num idioma abre em qualquer outro. O relatório e as exportações saem no idioma ativo.
- Alguma mensagem interna rara pode aparecer em português.

As traduções estão em `gui/locale`; `tests/test_gui_i18n.py` falha se faltar algum texto.

## Ontologia
Com dados (ARFF/CSV) e uma ontologia OWL aceite carregados, «Enriquecimento semântico (OWL)» fica marcado. Sem ontologia, ou se for rejeitada, fica desmarcado. Pode mudar a opção antes de treinar. Ao entrar no modo SCIENTIFIC / BENCHMARK aplica-se a mesma regra; se a tiver desmarcado à mão, fica desmarcada até carregar ficheiros novos. No modo SCIENTIFIC / BENCHMARK ela pode mudar o Oracle de todas as árvores; no Trepan-Reloaded (v4) é só um diagnóstico.

## Java
Só as ontologias OWL precisam do **Java 17** de 64 bits, para o raciocinador HermiT. Ao abrir, a aplicação procura o Java e mostra o estado no canto inferior direito.

| Estado | O que acontece |
|---|---|
| Java 17 ou mais recente | Tudo disponível. |
| Sem Java | Dados, treino, árvores, explicações, relatório e sessões funcionam. As ontologias não são ativadas e a aplicação diz porquê. |
| Versão anterior, ou Java que não responde | Um aviso explica o que fazer; as ontologias podem não carregar. |

Depois de instalar o Java, feche e abra o BIURI. Onde ele é procurado: `docs/REASONER_WINDOWS_V9_1.md`.

## Construir
Num Windows de 64 bits com Python 3.11 e ligação à Internet, na pasta do repositório:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

O script cria um ambiente próprio em `build\venv`, junta tudo em `dist\BIURI`, prova o executável e cria `dist\BIURI-windows.zip`. Na prova, o `BIURI.exe` percorre os quatro idiomas, treina um modelo pequeno, guarda e abre uma sessão, exporta o modelo, cria o relatório PDF e, se houver Java, usa o HermiT. Se algum passo falhar, o ZIP não é criado e a causa fica em `build\smoke.json`.

- `packaging/biuri.spec`: o que entra no executável.
- `.github/workflows/windows-package.yml`: faz o mesmo na CI.
- `TrepanApp.spec`, na raiz, é a receita antiga. Exige o Graphviz e já não é usada.

## Limites
- Não inclui o Graphviz, o TensorFlow nem os experimentos de `validation/`.
- Não há instalador nem atualização automática: para atualizar, substitua a pasta.
