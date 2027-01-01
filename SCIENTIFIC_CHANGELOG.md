# Scientific changelog

## 2027-01 — três correções no TREPAN Original

O baseline mudou a pedido explícito, e o Reloaded herda as duas primeiras correções. Os manifestos, pré-registos e resultados
anteriores mantêm o hash antigo de `core/trepan_original.py` (`2c53e2f6…` nas campanhas 4.1-b a 4.4): uma campanha nova precisa de
um manifesto versionado novo.

- **Poda:** juntar folhas com a mesma classe podia mudar a previsão, porque `predict` lia a distribuição do nó e não a das folhas.
  Quando as duas discordam, o nó passa a herdar a distribuição das folhas, ponderada pelo alcance. `pruning_audit_` indica a
  origem em `distribution_source`.
- **Procura m-of-n:** o χ² de independência estava invertido: aprovava partições idênticas e rejeitava as mais diferentes. Agora só
  se rejeita um candidato que deixa a partição igual. `mofn_alpha` fica sem efeito e mantém-se por compatibilidade.
- **Paridade na GUI:** o limite de atributos por nó escolhido no tuning (até 32) só chegava ao Reloaded; o Original ficava em 12.
  O benchmark não tinha este problema.

Efeito medido em iris, wine, breast_cancer e digits, 5 seeds cada (DEV, sem valor confirmatório):

- poda e m-of-n, com o orçamento do benchmark: as previsões de teste mudam em 1 de 20 partições (iris, accuracy média
  0,9526 → 0,9632; fidelidade igual). Antes, a poda alterava a função da árvore em 3 das 20; agora em nenhuma;
- limite de 12 → até 32 atributos, com o mesmo orçamento e sem o tuning da GUI:

| Dataset | Fidelidade com 12 | Fidelidade com até 32 | Accuracy com 12 | Accuracy com até 32 |
|---|---|---|---|---|
| breast_cancer | 0,9580 | 0,9217 | 0,9455 | 0,9063 |
| digits | 0,6947 | 0,7471 | 0,6916 | 0,7444 |
| wine | 0,9378 | 0,9422 | 0,9378 | 0,9333 |

## 2026-12 — C4.5 nativo com as regras do J48

O baseline C4.5 mudou a pedido explícito. Os manifestos, pré-registos e resultados anteriores mantêm o hash antigo de
`core/c45_j48_tree.py` (`bca2294a…`) e **não são comparáveis** com corridas novas: uma campanha nova precisa de um
manifesto versionado novo.

- o limiar de um atributo numérico é escolhido pelo ganho; o Gain Ratio só decide entre atributos;
- um atributo nominal é válido com dois ramos de peso suficiente, mesmo que tenha categorias raras;
- peso mínimo dos ramos numéricos, cortes avaliados e ganho médio calculados como no J48;
- *collapse* antes da poda e poda pessimista com *subtree raising* (`collapse_tree` e `subtree_raising`, ativos por omissão);
- corrigida a recursão infinita de `_extra_errors` em folhas impuras com peso inferior a 1;
- o modelo deixa de guardar a matriz de treino depois de `fit()`;
- `C45Tree.train_c45_tree(tune_hyperparameters=False)` treina com os valores canónicos; o valor por omissão não muda.

Comparação externa com o J48 predefinido (Weka 3.8.6) em 78 partições, com 83 elevações: as folhas são iguais em 77
(antes 11). A restante deve-se à tolerância absoluta de 1e-5 entre valores, que não foi adotada porque depende da unidade
de medida. As outras diferenças estão em `KNOWN_DEVIATIONS`.

Efeito no baseline, média de 5 seeds nas partições do benchmark (DEV, sem valor confirmatório):

| Dataset | Accuracy antes | Accuracy depois | Fidelidade ao MLP antes | Fidelidade ao MLP depois | Nós antes | Nós depois |
|---|---|---|---|---|---|---|
| breast_cancer | 0,9301 | 0,9217 | 0,9231 | 0,9175 | 17,0 | 19,8 |
| digits | 0,8529 | 0,8733 | 0,8431 | 0,8591 | 169,4 | 161,0 |
| iris | 0,9579 | 0,9579 | 0,9789 | 0,9789 | 8,6 | 7,8 |
| synthetic_3class | 0,7877 | 0,8338 | 0,7938 | 0,8431 | 30,6 | 29,8 |
| synthetic_binary | 0,8677 | 0,8585 | 0,8831 | 0,8492 | 21,8 | 19,4 |
| wine | 0,9289 | 0,9511 | 0,9156 | 0,9289 | 9,8 | 9,0 |

## 2026-08 — substituição do proxy CART pelo C4.5 nativo

- removido o CART-Entropy do treino, da interface e dos relatórios atuais;
- implementado Gain Ratio com filtro de ganho médio de Quinlan;
- adicionados ramos nominais multivalor e valores ausentes fracionários;
- adicionada poda pessimista por `confidence_factor`;
- mantido o C4.5 estritamente no espaço ARFF original e com rótulos reais;
- painel comparativo limitado a TREPAN Original, C4.5-Nativo e TREPAN Reloaded;
- MLP preservada apenas como oráculo interno para a fidelidade;
- Weka/Java não são dependências do projeto.

## 2026-08 — protocolo sem leakage e prova estatística

- seleção MLP por CV/holdout interno do treino;
- configuração de Trepan Original/Reloaded sem acesso ao teste final;
- seleção de features ontológicas ajustada apenas no treino;
- probabilidades OOF no MLP Residual Ontológico;
- aceitação ontológica por não-inferioridade conjunta;
- schemas estritos nas métricas;
- destilação com soft targets e temperatura;
- fidelidade Reloaded reportada contra oráculo ativo e MLP Original comum;
- bootstrap pareado, McNemar exato e guard de alegação forte;
- CV inválida de árvores substitutas pré-extraídas removida;
- baseline histórico CART-Entropy identificado e posteriormente substituído por C4.5-Nativo;
- gráfico identifica precisão ponderada, evitando confusão com accuracy;
- documentação de avaliação clínica, ablação e validação externa.

## 2026-08 — implementação integral dos dez controlos

1. `EvaluationProtocolGuard` bloqueia teste/external-test em seleção e uma
   segunda avaliação final na mesma execução.
2. Registo explícito de identidade do algoritmo e espaço de features; o
   residual é consultado por um wrapper no espaço enriquecido, preservando OWL.
3. OOF estratificado ou por paciente/grupo, com auditoria de cobertura por linha.
4. Schemas nominais e fingerprint; truncamento, alinhamento posicional e
   zero-padding silencioso foram removidos.
5. UI mostra accuracy, balanced accuracy, macro-F1, fidelidade, oráculo, espaço
   e guardião de alegações.
6. Destilação por massa probabilística, temperatura e ênfase na entropia.
7. Consultas ativas iterativas por discordância, incerteza, diversidade e
   proximidade contrafactual, usando apenas validação interna.
8. Poda cost-complexity e seleção Pareto com pisos de não-inferioridade para
   fidelidade e accuracy.
9. Validação biomédica: sensibilidade, especificidade, PPV/NPV, AUROC/AUPRC,
   Brier, ECE, calibração, decision curve, paciente/site/tempo e subgrupos.
10. Runner de ablação para o dataset carregado e benchmark reprodutível em seis
    datasets, com JSON/CSV/Markdown.

O carregamento de CLEAR tornou-se opcional: COGS e o motor interno não falham
quando TensorFlow/CLEAR está ausente; CLEAR falha de forma localizada e clara.

## 2026-08-29 — pipeline ontológico v6

- enriquecimento substituído por `OntologyProcessor.fit/transform`, com `fit`
  exclusivamente no treino externo;
- TBox e ABox auditadas separadamente; instâncias semelhantes a registos ou
  identificadores do teste bloqueiam a ontologia;
- schema estrito e eliminação de features constantes/duplicadas, sem
  truncamento ou zero-padding;
- quality gate com cobertura, score, ambiguidade e rejeição de ontologias
  genéricas;
- indivíduos de vocabulário controlado passam a mapear valores categóricos;
- reasoner HermiT/Pellet executado de verdade e falhas não são aceites como
  consistência;
- ordem nominal da classe preservada a partir do cabeçalho ARFF;
- benchmark refeito com TBoxes de Iris, Wine e Breast Cancer, 9 pares
  `sem OWL`/`com OWL` e teste externo bloqueado.

## V9.2 — Dataset-agnostic training hardening

- Introduzido contrato de dados explícito e serializável, evitando inferência silenciosa do alvo por posição.
- Pré-processamento passa a ser ajustado apenas no treino no caminho V9.2, com suporte seguro a categorias desconhecidas e valores em falta.
- A selecção de candidatos MLP em `run_full_mlp_optimization` deixa de consultar o holdout externo; o modelo escolhido é avaliado apenas depois da escolha.
- Calibração é aceite/rejeitada a partir de validação interna do treino; métricas reportadas depois descrevem o modelo final entregue.
- A ablação V9.2 usa a fábrica adaptativa de MLP e regista gate de capacidade do oráculo.
- O extractor CART historicamente denominado TREPAN é agora explicitamente distinguido de uma implementação canónica best-first/m-of-n.
- Nenhum resultado de `results/confirmatory_v7/` foi regenerado nesta implementação.

## 2026-09-29 — TREPAN Reloaded alinhado ao núcleo histórico

- `TrepanReloadedClassifier` passa a herdar directamente de `TrepanOriginalClassifier`.
- Semântica OWL actua no score dos splits e na geração/projectação das membership queries, não através de CART intermediário.
- Caminho principal OWL deixa de usar active-query CART, soft-tree, redistillation e pruning sklearn.
- Artefacto TREPAN deixa de manter referência ao MLP/oráculo após o treino.
- Validação dirigida: 30 testes aprovados; confirmatório V7 preservado byte-a-byte por SHA-256.

### V9.2 — ablação pareada sem troca de oráculo
A comparação Original vs Reloaded foi endurecida para impedir o confundidor de professor. Ambos consultam o mesmo MLP Original; no espaço OWL, `OriginalOracleProjection` apenas projecta as features antes da consulta. As estatísticas agregadas usam dataset como unidade e excluem oráculos que falham o gate de treino contra Dummy/C4.5.

## V9.2 — Semantic Real-Gain Contract

- A contribuição OWL passa a ser validada localmente também em dados reais internos do treino.
- O EFSR usa regiões prioritárias de erro com fallback top-k, sem consultar teste externo.
- Quando não existe efeito semântico mensurável, o Reloaded final é exactamente o TREPAN Original.
- A identidade/versionamento/hash da OWL ficam auditáveis na GUI e nos relatórios.
