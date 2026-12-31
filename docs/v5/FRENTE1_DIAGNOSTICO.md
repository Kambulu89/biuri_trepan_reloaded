# Frente 1 da v4.5 — diagnóstico do amostrador misto

## 1. Critério (fixado antes de comparar com o GMM)
Pergunta: as linhas geradas por `sampler="mixed"` parecem-se mais com linhas reais do que as do GMM da v4? Não há árvores, MLP nem rótulos.

- **Dados:** os 6 geradores de `validation/v5/synthetics.py`, com 100 e com 800 linhas de ajuste (um nó pequeno e um grande), sementes 1001 a 1010.
- **Amostradores:** `mixed`, `gmm` (v4), `copula` (só comparação, D5-a), `marginal` (Original) e `real`, uma amostra nova do gerador que mostra o valor ideal.
- **Medidas:** `|AUC − 0,5|` de um classificador que tenta distinguir 1000 linhas geradas de 1000 reais novas (5 dobras; 0 é o ideal) e percentagem de linhas impossíveis.

A frente 1 **passa** se as três condições se verificarem:
1. A diferença `gmm − mixed` em `|AUC − 0,5|`, média dos 12 casos por semente, tem limite inferior unilateral a 95 % acima de zero.
2. Em nenhum dos 6 geradores `mixed` é pior do que o GMM por mais de 0,02, em média.
3. Em nenhum gerador `mixed` produz mais linhas impossíveis do que o GMM.

Se falhar, a frente para, como manda o plano (§3), e decide-se com o utilizador.

**O que já se tinha visto:** uma execução de teste do `mixed` sozinho (semente 1, 800 linhas), que mostrou perda de correlação em `chain_binary` e `implied_binary` e 30 % de linhas impossíveis em `implied_binary`.
Os valores do GMM não tinham sido vistos.

## 2. Resultado: a frente 1 **falhou** (2026-12-31)
Falham as três condições. Ganho médio `gmm − mixed`: **−0,050** (limite inferior −0,054). Brutos: `results/v5/frente1_diagnostico.csv` (600 linhas).

`|AUC − 0,5|` médio; menor é melhor:

| Gerador | misto | GMM (v4) | cópula | marginal | real |
|---|---|---|---|---|---|
| `onehot` | **0,081** | 0,192 | 0,356 | 0,484 | 0,009 |
| `latent_binary` (caso favorável) | **0,082** | 0,124 | 0,133 | 0,243 | 0,015 |
| `ordinal` | 0,138 | 0,098 | **0,086** | 0,315 | 0,013 |
| `mixed` | 0,221 | **0,083** | 0,222 | 0,449 | 0,012 |
| `implied_binary` | 0,282 | **0,178** | 0,208 | 0,396 | 0,014 |
| `chain_binary` | 0,379 | **0,204** | 0,240 | 0,473 | 0,016 |

Linhas impossíveis: em `onehot`, 27,4 % no GMM e 0 % no misto; em `implied_binary`, 15,4 % no GMM e 36,0 % no misto.

**Porquê:** é o risco escrito no plano. Dentro de cada componente as variáveis discretas são independentes, e 5 componentes não chegam para pares muito ligados. O GMM tem covariância completa e guarda essas ligações, apesar do arredondamento.
O que se ganha vem de tratar cada bloco one-hot como uma só variável.

## 3. Exploração posterior (sementes 2001 a 2004; não decide nada)
`python -m validation.v5.explore_frente1_alternatives`

| Gerador | GMM (v4) | GMM + blocos one-hot | misto, até 20 componentes | árvore de Chow-Liu |
|---|---|---|---|---|
| `onehot` | 0,203 | 0,092 | 0,092 | **0,069** |
| `latent_binary` | 0,125 | 0,125 | **0,095** | 0,168 |
| `ordinal` | **0,097** | **0,097** | 0,120 | 0,279 |
| `mixed` | **0,093** | **0,093** | 0,215 | não se aplica |
| `implied_binary` | 0,187 | 0,187 | 0,260 | **0,156** |
| `chain_binary` | 0,195 | 0,195 | 0,319 | **0,054** |

- **GMM + blocos one-hot:** o GMM da v4 e, em cada bloco, fica a 1 a coluna com o maior valor antes do arredondamento. Sem blocos é igual à v4. As linhas com blocos inválidos descem de 27,5 % para 0 %.
- Mais componentes não resolvem. A árvore de Chow-Liu ganha onde os dados têm a forma dela e perde muito nos ordinais.
- **Limite:** a alternativa só ajuda dados com colunas one-hot completas. Em binárias soltas nada muda face à v4.

## 4. Estado
`sampler="mixed"` fica desligado e não entra na v4.5. A alternativa precisa de decisão do utilizador, de um critério próprio e de sementes novas.
