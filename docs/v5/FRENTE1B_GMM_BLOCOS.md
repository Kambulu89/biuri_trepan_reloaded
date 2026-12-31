# Frente 1b da v4.5 — GMM da v4 com blocos one-hot

Pedida pelo utilizador em 2026-12-31, depois de a frente 1 falhar (`FRENTE1_DIAGNOSTICO.md`). Opção `sampler="gmm_blocks"`, desligada por omissão.

**Mecanismo:** o GMM da v4 sem alterações; em cada bloco one-hot fica a 1 a coluna com o maior valor antes do arredondamento. Sem blocos no treino, é a v4.

## 1. Critério (fixado antes de correr)
- **Dados:** 5 geradores com blocos (`BLOCK_SCENARIOS`). `onehot_many`, `onehot_independent` e `onehot_continuous` são novos; `onehot` e `mixed` já entraram na exploração.
- **Casos:** 100 e 800 linhas de ajuste; sem caminho e com um caminho de um teste sobre um bloco; sementes novas, 3001 a 3010.
- **Medidas:** as da frente 1, `|AUC − 0,5|` contra 1000 linhas reais novas e percentagem de linhas impossíveis.

Passa se as quatro condições se verificarem:
1. Ganho médio sobre o GMM com limite inferior unilateral a 95 % acima de zero, nos 5 geradores **e** só nos 3 novos.
2. Em nenhum gerador é pior do que o GMM por mais de 0,01, em média.
3. Em nenhum gerador produz mais linhas impossíveis do que o GMM.
4. Sem blocos one-hot, as amostras são iguais às da v4 byte a byte.

Passar significa só que as consultas são mais realistas. O efeito em accuracy e fidelidade mede-se na campanha DEV, depois do piloto de custo e da ordem do utilizador.
