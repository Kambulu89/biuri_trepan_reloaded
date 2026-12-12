# Ontologia enriquecida (v2) — protocolo da avaliação

Escrito e versionado **antes** de qualquer avaliação com rótulos. A ontologia v2 foi desenhada só a partir do nome e da descrição
das colunas e de classificações clínicas publicadas; o desfecho (`Murio`), as partições e os resultados não foram consultados.
A v1 (`pacientes_intensiva_2019_2021.owl`) não é alterada.

## 1. O que a v2 acrescenta (só construções que o BIURI usa)

| Construção OWL | Mecanismo do BIURI que a consome | O que se declara |
|---|---|---|
| `rdfs:subPropertyOf` para super-propriedades de agrupamento | `OntologyProcessor._fit_hierarchical_specs` (agregado padronizado por grupo, ajustado só no treino) e grupos do grafo semântico | 15 agrupamentos clínicos transversais (secção 2) |
| `rdfs:range` `xsd:integer` com facetas `xsd:minInclusive`/`maxInclusive` | `OntologySemanticGraph.domain_constraints`: as consultas sintéticas do Reloaded ao MLP ficam dentro do domínio (inteiros, limites) | 80 indicadores 0/1 → inteiro [0, 1]; `Edad` inteiro [0, 120]; `Apache` inteiro [0, 71] (escala APACHE II); `mes_ingreso` inteiro [1, 12]; `anio_ingreso` inteiro [2019, 2021] (período do estudo, do nome do dataset); `Tiempo exacto de ventilacion` ≥ 0 |
| `rdfs:comment` com a definição clínica de cada classe e agrupamento | Explicações do extrator (`rdfs_comment` dos conceitos) | Definições em português, com a fonte |

Não se declaram relações derivadas (`derivedRelation`) nem famílias de medida: não há, nestas colunas, uma relação aritmética clínica
justificável sem consultar os dados. Rótulos das propriedades (= nomes das colunas), classes, domínios e indivíduos da v1 mantêm-se.

## 2. Agrupamentos (super-propriedades)

| Agrupamento | Colunas | Fonte |
|---|---|---|
| Patógeno ESKAPE | germes intra/extra: Acinetobacter, Pseudomonas aeruginosa, S. aureus (MRSA e MSSA), Klebsiella, Enterobacter cloacae | Rice, J Infect Dis 2008 (ESKAPE) |
| Gram-negativo (qualquer origem) | Acinetobacter, Pseudomonas (intra e extra), Klebsiella, Enterobacter, E. coli | Classificação de Gram |
| Gram-positivo (qualquer origem) | S. aureus MRSA/MSSA (intra e extra), S. pneumoniae | Classificação de Gram |
| S. aureus resistente à meticilina | MRSA intra e extra | Definição de MRSA |
| Infeção respiratória / intra-abdominal / de partes moles / da corrente sanguínea (qualquer origem) | par intra + extra de cada local | Classificação por local de infeção |
| Antibiótico AWaRe «Access» | metronidazol, amoxicilina-sulbactam (`trifamox`), gentamicina, amicacina | OMS, AWaRe 2023 |
| Antibiótico AWaRe «Watch» | ceftriaxona, azitromicina, meropenem, cefepima, piperacilina-tazobactam, vancomicina | OMS, AWaRe 2023 |
| Suporte do choque | norepinefrina, dobutamina, hidrocortisona | Surviving Sepsis Campaign 2021 |
| Suporte vital avançado | modos invasivos (`vent_vc`, `vent_vcrp`, `vent_pc`, `vent_avm`, `vent_autoflow`, `vent_ps_asv`) + norepinefrina, dobutamina | Suporte de órgão (respiratório e cardiovascular), como no SOFA |
| Admissão cirúrgica ou por trauma | `dx_status_postoperatorio`, `dx_politrauma` | Categoria de admissão do APACHE II |
| Admissão médica (não operatória) | restantes `dx_*` | Categoria de admissão do APACHE II |

`antibioprofilaxis` não entra no AWaRe (não identifica o fármaco). Todas as atribuições clínicas **devem ser revistas por um clínico**.

## 3. Avaliação (fixada antes de correr)

- **Execução:** `scripts/biuri_cli.py train-production --data pacientes_intensiva_2019_2021.arff --target Murio --owl <v1|v2> --seed S --semantic-attribution`.
- **Sementes:** 0 a 9 (10 por ontologia, 20 execuções). Todas reportadas; nenhuma excluída ou repetida.
- **Comparação principal (emparelhada por semente):** Reloaded v2 − Reloaded v1, em accuracy (rótulos reais) e fidelidade ao MLP, no teste de cada
  execução. O Original, o C4.5 e o MLP não usam a OWL: devem ser iguais nas duas ontologias (verificação de integridade).
- **Hierarquia (CLAUDE.md):** por semente, `Reloaded > Original`, `Reloaded > C4.5`, `Original > C4.5` em accuracy e `Reloaded > Original`, `Reloaded > C4.5`
  em fidelidade, para cada ontologia.
- **Atribuição à ontologia:** estado do guarda de atribuição (controlos permutado, grupos aleatórios e engenharia convencional, só no treino).
- **Complementares:** balanced accuracy, macro-F1, nº de nós.
- **Leitura:** um único dataset = uma unidade de inferência. Intervalos por bootstrap sobre as 10 sementes descrevem a variação dentro deste dataset;
  não sustentam generalização. A v2 só se descreve como melhor se accuracy **e** fidelidade melhorarem em média; uma só é compromisso.
- **Proibido:** alterar a v2 depois de ver estes resultados para os melhorar. Erros de construção (reasoner inconsistente, gate) corrigem-se antes da avaliação.
