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

## 2. Resultado: a frente 1b **passou** (2026-12-31)
As quatro condições verificam-se. Brutos: `results/v5/frente1b_diagnostico.csv` (600 linhas). Uma primeira execução excedeu o limite de tempo sem mostrar nem gravar resultados; repetiu-se o mesmo comando.

- Ganho médio em `|AUC − 0,5|`: **0,069** (limite inferior 0,066); só nos 3 geradores novos, 0,081 (0,076).
- Sem blocos one-hot, as amostras são iguais às da v4 byte a byte nos 4 geradores testados.

| Gerador | Ganho sobre o GMM | Impossíveis, GMM | Impossíveis, 1b |
|---|---|---|---|
| `onehot_independent` | 0,183 | 49,0 % | 0 % |
| `onehot` | 0,102 | 27,2 % | 0 % |
| `onehot_many` | 0,060 | 16,1 % | 0 % |
| `onehot_continuous` | 0,000 | 0,15 % | 0 % |
| `mixed` | 0,000 | 0,05 % | 0 % |

**Leitura:** o ganho aparece quando os dados são quase só one-hot. Com variáveis contínuas ligadas às categorias, o GMM da v4 já gerava blocos válidos e a correção não acrescenta nada.
Falta saber se isto melhora a árvore: mede-se na campanha DEV.

## Correções depois do piloto de custo
- **Bloco vazio:** um nó cujas linhas não têm nenhuma categoria ativa fazia o amostrador rebentar. O bloco fica a zeros.
- **Regiões sem linhas válidas:** o recurso marginal da v4 ignorava os blocos, inventava linhas impossíveis e a árvore crescia em zonas vazias. Agora
  sorteia cada bloco inteiro; se nada servir, o nó fica folha (`QUERY_GENERATION_FAILURE`, regra do Original). Nos dados da falha: linhas do recurso
  de 28 230 para 388, tempo de 139 s para 16 s (v4: 34 s), nós de 61 para 21.
- **Limite do diagnóstico acima:** repetido com o código corrigido, dá o mesmo resultado byte a byte, porque nunca chega a essas regiões. A correção
  está coberta por testes próprios e pela repetição da unidade que falhava, não por esta tabela.
