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
