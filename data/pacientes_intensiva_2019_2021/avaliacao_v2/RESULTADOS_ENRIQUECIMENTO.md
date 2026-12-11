# Ontologia v2 contra v1 — resultados (protocolo em `../PROTOCOLO_ENRIQUECIMENTO.md`)

20 execuções de `scripts/biuri_cli.py train-production --semantic-attribution` (sementes 0–9 × v1/v2), código do ramo `feat/uti-ontologia-enriquecida`
(= `main` `4ab3e84` + ontologia), 1 thread BLAS/OpenMP, 2026-12-11. Todas terminaram com código 0; nenhuma excluída ou repetida.
Tabela completa: `RESULTADOS.txt`; relatórios brutos: `relatorios/` (reconstrução: `python analisar.py relatorios`, verificado igual byte a byte).

## 1. Limite da avaliação (descoberto depois de correr, reportado sem alterar nada)

O comando pré-registado **não ativa o enriquecimento semântico**: nas 20 execuções o professor é `mlp_original` com o motivo
`semantic_enrichment_not_requested` e o Reloaded trabalha no espaço original (`reloaded_feature_space: original`). Por isso, **os 14 agregados novos da v2 não
entraram em nenhuma árvore**. O que esta avaliação mede da v2 é o efeito no grafo semântico: restrições de domínio (85 colunas inteiras/limitadas) e as
ligações por `subPropertyOf` usadas na pontuação e na amostragem do Reloaded. Os agregados são consumidos pelo caminho da GUI (MLP Ontológico / espaço
enriquecido), que não foi avaliado aqui.

## 2. Integridade

MLP, TREPAN Original e C4.5 não usam a OWL: accuracy, fidelidade e nº de nós **iguais em v1 e v2 nas 10 sementes**. O MLP (oráculo) é o mesmo nos dois lados.

## 3. Comparação principal: Reloaded v2 − Reloaded v1 (teste, emparelhada por semente)

| Métrica | Média | IC95 (bootstrap, 10 sementes) | >0 / =0 / <0 |
|---|---|---|---|
| Accuracy | **+0,7 pp** | [−0,4; +2,1] | 3 / 5 / 2 |
| Fidelidade ao MLP | **+0,4 pp** | [−0,8; +1,5] | 3 / 5 / 2 |
| Balanced accuracy | +1,4 pp | [−0,4; +3,8] | 3 / 5 / 2 |
| Macro-F1 | +1,6 pp | [−0,7; +4,4] | 3 / 5 / 2 |
| Nº de nós | +2,6 | [−2,6; +8,0] | 3 / 5 / 2 |

As duas métricas principais melhoram **em média** (critério do protocolo), mas os intervalos incluem 0 e em 5 das 10 sementes o Reloaded é idêntico nas
duas ontologias. **Estado: melhoria observada, não sustentada** — e só dentro deste dataset (uma unidade de inferência).

## 4. Hierarquia (CLAUDE.md) e atribuição

| | v1 | v2 |
|---|---|---|
| Reloaded > Original (accuracy) | 0/10 | 2/10 |
| Reloaded > Original (fidelidade) | 0/10 | 0/10 |
| Reloaded > C4.5 (accuracy) | 2/10 | 4/10 |
| Original > C4.5 (accuracy) | 3/10 | 3/10 |
| Cinco condições em conjunto | **0/10** | **0/10** |
| Reloaded − Original, accuracy (média, IC95) | −0,8 pp [−1,7; 0,0] | −0,1 pp [−0,7; +0,6] |
| Reloaded − Original, fidelidade (média, IC95) | −0,9 pp [−2,0; 0,0] | **−0,5 pp [−1,2; −0,03]** |
| Atribuído à ontologia (controlos) | 3/10 | 4/10 |

- Com a v2 o Reloaded fica ao nível do Original em accuracy, mas **abaixo em fidelidade** (intervalo abaixo de 0). Nas sementes em que a ontologia é
  atribuída, o estado é sempre `SEMANTIC_EFFECT_WITHOUT_FIDELITY_GAIN`.
- `Original > C4.5` só em 3/10 sementes (média −1,2 pp, IC abaixo de 0): nas outras 7 a hierarquia completa é `HIERARCHY_INFEASIBLE` com os baselines fixos.
- O C4.5 tem a melhor balanced accuracy (≈ 0,70 contra ≈ 0,62 dos TREPAN).

## 5. O obstáculo principal é o oráculo

O MLP acerta 81–88 % no teste, perto da classe maioritária (`NO`: 81,5 % das linhas); balanced accuracy 0,66 (+0,16 acima do acaso, IC [+0,12; +0,19]).
O estado do oráculo é `oraculo_invalido` em 2 das 10 sementes. Uma árvore que imita um oráculo fraco herda os seus erros: a fidelidade dos TREPAN já é
0,87–0,98, e a margem para a ontologia melhorar a accuracy por essa via é pequena.

## 6. Conclusão

A v2 é estruturalmente válida (HermiT consistente, gate aceite, mapeamento igual à v1) e, no mecanismo que esta avaliação ativou, produz uma melhoria
pequena e não sustentada sobre a v1. Não cumpre a hierarquia do projeto e não melhora a fidelidade face ao Original. Nada foi alterado na v2 depois
destes resultados.
