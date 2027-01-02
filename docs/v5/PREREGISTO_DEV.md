# v4.5 — Pré-registo da campanha DEV das frentes 1 e 2 (APROVADO)

**Estado:** aprovado pelo utilizador em 2026-12-31, sem alterações às regras. Nenhuma métrica foi vista. A campanha só se lança depois de congelada
(`CONGELAMENTO_DEV.json`) e com nova ordem. Executor: `validation/v5/eval_dev.py`; relatório: `validation/v5/report_dev.py`.

## 1. Dados
Sintéticos de `validation/v5/synthetics.py` (`DEV_PROBLEMS`), com 400 e 1500 linhas de treino e 2000 independentes para avaliar:

| Grupo | Problemas |
|---|---|
| A. One-hot (frente 1) | `onehot`, `onehot_many`, `mixed` |
| B. Multiclasse (frente 2) | `regions_k3`, `regions_k5`, `regions_k7`, `rare_k5` |
| C. Sem mecanismo | `binary_chain`, `null_k5` (classe independente das variáveis) |
| D. Reais, só regressão | iris, wine, breast_cancer, digits: treino em T₁, avaliação em H, ambos dentro do treino; o teste externo não se usa |

Os 12 datasets da 4.4 e os 21 da confirmação não entram.

## 2. Sementes e braços
- 10 sementes, 9101–9110. A 9001 foi usada nos pilotos e fica fora.
- Unidade = problema × tamanho × semente: 18 configurações sintéticas e 4 reais, **220 unidades**.
- Braços: MLP, C4.5, Original, `base_v4`, `v4_nodes` (v4 com o orçamento do refinamento, sem o mecanismo), `f1_blocks`, `f2_refine`, `f2_soft`, `v45`.
- O mesmo MLP congelado para todos os braços de uma unidade.

## 3. Decisão, por frente
Métricas, sempre separadas: accuracy (rótulos reais) e fidelidade ao MLP. Diferenças emparelhadas por unidade contra `base_v4`; limites
unilaterais a 95 % por bootstrap estratificado por configuração. Uma frente entra na v4.5 só se cumprir **tudo**:

1. **Ganho** no seu grupo (A para `f1_blocks`; B para `f2_refine` e `f2_soft`): limite inferior acima de 0 nas duas métricas.
2. **Não-inferioridade** nos outros grupos: limite inferior acima de −1 pp nas duas métricas. Em D avalia-se a média dos quatro.
3. **Tempo:** soma dos tempos do braço / soma dos tempos da v4 ≤ 2, **no grupo da própria frente** (mais exigente do que em todas as unidades).
4. Só `f2_refine`: ganho também sobre `v4_nodes` no grupo B, com limite inferior acima de 0 nas duas métricas. Sem isto, o ganho seria só de ter mais nós.

Se passarem todas, a v4.5 é o braço `v45`, que tem de cumprir 2 e 3 (tempo em A+B). Se passar só uma parte, a combinação das aprovadas corre-se à
parte nos mesmos dados, com as regras 2 e 3. Se nenhuma passar, a v4 fica como está.

Precisões para o relatório, escritas depois da aprovação e antes de qualquer resultado (nenhuma torna uma regra mais fácil):
- cada configuração tem o mesmo peso dentro do grupo; 10 000 reamostragens das sementes dentro de cada configuração, com semente 0; limite = percentil 5;
- na regra 2, cada um dos outros grupos tem de cumprir por si; a `v45` e as combinações têm de cumprir nos quatro grupos;
- o tempo de uma combinação mede-se nos grupos das suas frentes; a `base_v4` da combinação tem de repetir a da campanha principal;
- se as três frentes passarem e a `v45` não cumprir 2 e 3, a v4 fica como está.

As constantes dos mecanismos não se ajustam depois de ver resultados. Um ganho em sintéticos feitos à medida do mecanismo não prova nada em dados reais.

## 4. Falhas
A primeira falha fica registada e impede novos lançamentos. Uma unidade só se repete por erro técnico, com o mesmo código. Um erro de código pára a campanha. Nenhuma unidade se exclui pelo resultado.
Relatório só com as 220 completas; sem leituras parciais.

## 5. Custo, medido no piloto (semente 9001, 4 processos, só tempo e RAM)
10 unidades em 10, sem falhas; brutos em `results/v5/custo_dev/`.

| Face à v4 (soma dos tempos) | Todas | Grupo da frente |
|---|---|---|
| `v4_nodes` | 1,20× | 1,12× (B) |
| `f1_blocks` | 0,80× | 0,55× (A) |
| `f2_refine` | 1,51× | 1,57× (B) |
| `f2_soft` | 1,05× | 0,99× (B) |
| `v45` | 1,43× | 1,30× (A+B) |

- Por unidade: 3 a 39 minutos; o pior caso do refinamento foi 1,99× e o da `v45` 2,26×, ambos em `rare_k5`. É uma medição por caso: os tempos têm ruído.
- Reais, medidos depois: iris 26 s, wine 97 s, breast_cancer 224 s, digits 2642 s. Não entram na tabela acima.
- Campanha: cerca de **11 horas** com 4 processos (10 a 13). Nove das 18 configurações sintéticas não foram medidas e estimam-se pelas parecidas.
- RAM: pico de 1,77 GB por processo (digits); limite de paragem 4 GB. Ambiente: Python 3.13, com as versões fixadas em `CONGELAMENTO_DEV.json`.

O primeiro piloto expôs dois defeitos do amostrador da frente 1, corrigidos antes de qualquer métrica; ver `FRENTE1B_GMM_BLOCOS.md`.
