# Frente 2 da v4.5 — refinamento sem poda e folhas suaves multiclasse

Estado (2026-12-31): **implementada e testada; sem resultado científico.** Desligada por omissão. O efeito mede-se na campanha DEV, depois do piloto de custo e da ordem do utilizador.

## Refinamento (`refinement=True`)
1. A árvore da v4 cresce primeiro e não muda. Só se acrescentam expansões.
2. Cada folha recebe 100 consultas novas; expande-se primeiro a de maior `alcance × desacordo com o Oracle`.
3. A expansão só fica se o ganho pagar os bits do teste e da folha extra e se, em 400 consultas novas, o erro descer com limite inferior unilateral a 95 % acima de zero.
4. Teto: 25 % de nós e de consultas a mais (`refined_budget`). O controlo `v4+nós` recebe o mesmo, sem o mecanismo.

## Folhas suaves (`soft_leaves="shrunk"`)
Só em multiclasse e só nas folhas que a v4 deixa constantes por falta de linhas reais. Ajusta-se uma regressão multinomial com 1 ou 2 variáveis às probabilidades do Oracle, encolhida para a do nó-pai.
O suporte exigido passa de `max(30, 10·K)` para `10 × (variáveis + 1)` linhas reais. A força do encolhimento e a temperatura escolhem-se fora da dobra.
A folha só fica se, fora da dobra, não descerem a concordância nem a balanced accuracy face ao Oracle, e se as probabilidades melhorarem.

**Diferença face ao plano (§4):** a temperatura escolhe-se nas 3 dobras da folha e não num `val_fold` único, para não retirar linhas ao treino.

## O que está provado
- Desligada: consultas, árvore e previsões iguais byte a byte às de `aed49ca` (8 casos, `validation/v5/equivalence_off.py`).
- Com um Oracle constante ou de ruído, 0 expansões aceites e previsões iguais às da v4.
- Rótulos reais trocados não mudam nada. O teto de consultas e a profundidade máxima são respeitados. Em problemas binários as folhas são as da v4.

**A saber:** em 8 configurações pequenas de teste, foram tentadas poucas folhas suaves e aceites menos ainda (0 a 2 por árvore), com efeito quase nulo na classe prevista. Os critérios não foram alterados por causa disso.
