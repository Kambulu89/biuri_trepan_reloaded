# D-14 — orçamento exequível em 4 núcleos (aprovado; ressalva: aceleração exata antes do congelamento do v2)

Estado: **APROVADA pelo responsável em 2026-12-13** (teto n ≤ 5 000 com subamostragem estratificada determinística por SHA-256 nos 6 datasets
maiores; λ ≤ 0,40, com 0,80 só como extremo histórico; seleção completa só em R6/R7, controlos herdam a configuração; faseamento: 6 pequenos
primeiro, depois os 6 com teto). Nada aqui foi ajustado com resultados confirmatórios (nenhum dataset confirmatório foi ainda carregado).

**Ressalva operacional obrigatória (decisão do responsável):** implementar e validar a **aceleração exata do tuning** (prova de equivalência por
unidade) logo a seguir e **antes de congelar o v2**. Se, depois da aceleração e do lote dos 6 pequenos, o lote grande continuar acima de um orçamento
realista, o teto pode baixar de 5 000 para **3 000** linhas, **antes** do congelamento final do v2 (nunca depois de ver resultados do lote grande).
Decisão do responsável (2026-12-13): combinar (1) aceleração exata do tuning, (2) teto global agnóstico de dimensão por subamostragem
estratificada determinística pré-registada e (3) faseamento retomável com seleção completa só nos braços principais.

## 1. Custo estimado (modelo do Doc. 10 §4, 12 datasets × 10 sementes confirmatórias)

Referência medida: breast_cancer, n_treino 426 (tuning 263 s; Reloaded + OWL 46,4 s por árvore). «Otimista» = escala linear em n;
«pessimista» = expoentes observados (tuning n^1,59; Reloaded n^1,84), confundidos com p e com o nº de nós — ordens de grandeza.
**Antes de qualquer aceleração.** Horas de relógio ≈ CPU-horas / 4.

| Cenário | CPU-h otimista | CPU-h pessimista |
|---|---|---|
| Doc. 10 A (sem teto, \|G\| = 8, 5 braços selecionam) | 2 628 | 42 281 |
| Sem teto, \|G\| = 7 (λ ≤ 0,40), só R6/R7 selecionam | 1 169 | 18 959 |
| Teto n ≤ 10 000, \|G\| = 7, só R6/R7 | 685 | 4 830 |
| **Teto n ≤ 5 000, \|G\| = 7, só R6/R7 (proposta)** | **419** | **1 746** |
| Teto n ≤ 5 000, \|G\| = 8 (com λ = 0,80), só R6/R7 | 459 | 1 905 |

Com a proposta: 105 a 440 horas de relógio em 4 núcleos, antes da aceleração. Por dataset (otimista / pessimista, CPU-h):
vehicle 8 / 9 · banknote 13 / 21 · car 16 / 32 · steel 18 / 40 · rice 36 / 135 · spambase 44 / 189 · cada um dos 6 com teto
(shoppers, dry bean, mushroom, bank, phishing, magic) 47 / 220. O cálculo está em `D14_custos.txt` (mesma pasta).

## 2. Valores propostos

### 2.1 Aceleração exata (primeiro; sem aproximações)
- Alvo: o tuning estrutural (79 % do tempo por unidade em DEV). Candidatos, por ordem de risco: memoização exata de ajustes repetidos entre
  braços/dobras (já existe em parte), reutilização da matriz de consultas e das respostas do oráculo entre candidatos que partilham o prefixo da
  árvore, e chamadas `predict_proba → predict` unificadas quando só a classe é usada.
- **Critério de aceitação de cada otimização:** `validation/benchmark/equivalence_report.py` **e** a comparação por unidade
  (`docs/b1b4/manifest_v2/equivalencia_v1_bb2a3c6/comparar_por_unidade.py`) iguais com tolerância 0 nas 5 unidades DEV do A1. Uma otimização que
  mude um único valor é rejeitada.
- O ganho real só se conhece medindo; a estimativa da secção 1 não o assume.

### 2.2 Teto global de dimensão (regra EC3 adicional, agnóstica)
- **n ≤ 5 000 linhas** por dataset, depois da limpeza EC5–EC7 e antes de qualquer partição.
- Se n > 5 000: **subamostra estratificada pelo alvo, determinística**: dentro de cada classe, as linhas são ordenadas por
  `SHA-256("BIURI-CONFIRM-v2/subsample/" + dataset_id + "/" + índice_original)` e retêm-se as primeiras, com quotas por classe proporcionais às
  frequências originais (arredondamento por maiores restos) e mínimo de 30 por classe (EC3).
- Aplica-se a 6 dos 12: shoppers, dry bean, mushroom, bank marketing, phishing, magic. Mesma subamostra para todos os braços e sementes;
  índices retidos e o seu hash ficam no manifest. Não usa nenhum resultado de modelo.
- Limitação declarada: as conclusões nesses 6 datasets referem-se à subamostra de 5 000 linhas.

### 2.3 Seleção e grelha
- **Seleção completa (K = 3 dobras internas × |G| candidatos) só nos braços principais R6 e R7.** Os controlos (permutado, aleatório,
  convencional) herdam a configuração selecionada pelo braço real correspondente. Perde-se «igual oportunidade de seleção» para os controlos;
  declarado como limitação.
- **Teto de λ do B1-B: 0,40** ⇒ grelha `[0; 0,05; 0,10; 0,20; 0,40]`, \|G\| = 1 + 5 + 1 = 7. Recomendação: o λ = 0,80 (desvio máximo de 89 %:
  um candidato com 11 % do ganho estatístico pode vencer) fica só como extremo histórico, fora da seleção confirmatória. Poupa ~9 % do custo.

### 2.4 Faseamento retomável
- **Estágio 1a:** os 6 datasets com n ≤ 5 000 nativo (vehicle, banknote, car, steel, rice, spambase); ~135 CPU-h otimista.
- **Estágio 1b:** os 6 com teto, pela ordem fixa da lista confirmatória.
- Cada unidade (dataset × semente) é um processo retomável (`tuning_checkpoint`); política global `--max-wall-time-per-unit`, que marca a
  unidade como `resource_limit_exceeded` e nunca muda a configuração científica para terminar.
- Antes do Estágio 1a: medir **uma unidade por dataset** (semente 1) só para custo, sem ler métricas, e rever esta estimativa.

## 3. Decisões
1. Teto **n ≤ 5 000** e regra de subamostragem: aprovados (pode baixar para 3 000 antes do congelamento, ver ressalva).
2. Teto de **λ = 0,40** (λ = 0,80 só histórico): aprovado.
3. Herança da configuração pelos controlos: aprovada (limitação declarada).

## 4. Revisão depois da aceleração exata (passo 4, 2026-12-14)

Medição **sem carga paralela**, uma execução de cada vez, mesma máquina: `main` `bee2a76` contra `perf/opt4-chi2` `805d2b7` (PR #43).
Resultados das duas versões iguais com tolerância 0 nas duas unidades. Cálculo: `D14_revisao_aceleracao.txt`.

| Unidade | Tuning | Árvore Reloaded + OWL | Unidade completa |
|---|---|---|---|
| `digits`/42 (n_treino 1 347, p 64) | 2 835 → 2 171 s (−23 %) | 148,0 → 138,8 s (−6 %) | 3 168 → 2 470 s (−22 %) |
| sintético 4 000 (n_treino 3 000, p 16) | 691 → 512 s (−26 %) | 24,5 → 16,3 s (−33 %) | 760 → 558 s (−27 %) |

**Estimativa revista** (fatores conservadores: tuning ×0,766, árvores ×0,938), 12 datasets × 10 sementes, |G| = 7, seleção só em R6/R7:

| Teto | Antes (CPU-h otim. / pess.) | Com aceleração (CPU-h) | Relógio em 4 núcleos |
|---|---|---|---|
| n ≤ 5 000 | 419 / 1 746 | **383 / 1 605** | 96–401 h |
| n ≤ 3 000 | 283 / 800 | **258 / 733** | 65–183 h |
| Lote pequeno (6 datasets com n ≤ 5 000), com aceleração | — | **124 / 391** | 31–98 h |

**O que o modelo assume (resposta à pergunta do responsável):**
- O **tuning estrutural** conta **uma vez por unidade** e é partilhado pelos braços C–F, como faz o runner. O **MLP/oráculo** é treinado uma vez por
  unidade e partilhado (nem entra no custo). Não há repetição destes dois.
- **Sobrestima** em dois pontos: todas as árvores são avaliadas ao custo do Reloaded + OWL (no breast_cancer, 46,4 s contra 2,5 s do Original), e não
  se desconta a memoização de candidatos idênticos (o λ = 0 repete o ranking estatístico).
- O que domina é a **seleção** (K × |G| ajustes do Reloaded por braço selecionado), onde a aceleração rende menos (−6 % no `digits`): por isso a
  estimativa só baixa ~9 %.

**Calibração:** o modelo (escala só em n, a partir do breast_cancer) erra muito nas duas direções: tuning do `digits` medido 2 835 s contra
832–1 640 s previstos (p = 64 pesa); sintético medido 691 s contra 1 852–5 859 s previstos (árvores pequenas). Além disso, a mesma unidade do `digits`
com o mesmo código demorou 1 870 s numa sessão e 3 168 s noutra (variação da máquina na nuvem): os **rácios** entre versões são fiáveis, os
**tempos absolutos** não. Conclusão: a decisão 5 000 vs 3 000 deve usar a medição de **uma unidade por dataset confirmatório** (só custo, sem ler
métricas), já prevista no §2.4, e não este modelo.
