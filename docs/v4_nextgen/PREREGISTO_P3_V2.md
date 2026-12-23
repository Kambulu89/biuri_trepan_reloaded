# Pré-registo P3-v2 — o mecanismo ontológico usa a ontologia certa?

Estado: **APROVADO pelo utilizador em 2026-12-21 (P3v2-a a P3v2-e).** Antes do congelamento só correram testes e a medição de custo (seed 5999,
fora da contagem). Hashes congelados em `docs/v4_nextgen/PREREGISTO_P3_V2.sha256`.
Origem: P3 não suportada na `porta-d1` (`results/porta_d1/REPORT.md`). Essa conclusão **mantém-se**; a P3-v2 é um estudo novo, com dados novos.

## 1. O que se aprendeu com os brutos da `porta-d1` (exploratório, observed_only)

**1.1 Porque é que a permutada gera sempre 8 agregados.** É por construção. `ShuffledSemanticProvider` conserva de propósito o nº de
derivadas, os tamanhos dos grupos, os pesos e o nº de relações; só troca as colunas de origem. O sintético tem 8 grupos, logo 8 agregados.
A contagem não diz nada sobre a qualidade da ontologia.

**1.2 Porque é que a permutada usa mais features semânticas.** Acontece nas **8 configurações**, não em duas (médias 2,4–4,4 contra 2,0–2,8).
Com os grupos certos, o sinal concentra-se nos poucos agregados dos grupos informativos. Com as colunas trocadas, dispersa-se: cada
agregado recebe um pouco de vários grupos e a árvore precisa de juntar mais. Exemplo (n=1200, K=2, seed 201), razão de correlação de cada
agregado com a classe: certos 0,65 / 0,24 / 0,14 / 0,10 / ≤ 0,03; permutados 0,33 / 0,32 / 0,27 / 0,26 / 0,16 / 0,14 / 0,08 / 0,05.
Consequência: **«features semânticas usadas» não mede benefício da ontologia** e não será usada como tal.

**1.3 Defeitos dos controlos antigos.**
| Controlo | O que se verificou | Correção |
|---|---|---|
| `r_to_perm` | Usa duas permutações independentes: uma para as colunas dos agregados, outra para os rótulos dos grupos. Um agregado tem em média ~13 % das suas colunas no grupo cujo rótulo recebe. Não é «uma ontologia errada», é uma ontologia incoerente | Permutação **acoplada** (`NamePermutedOwlProvider`, já existe) |
| `r_to_perm` | Pode deixar pares certos juntos acima do acaso: retenção até 0,188, contra 0,103 esperados | Retenção ≤ acaso, garantida na construção (medido: máx. 0,100 em 30/30) |
| `r_to_rand` | Só torna aleatórios os grupos do m-of-n. Os **8 agregados verdadeiros mantêm-se** | `DecoupledRandomOwlProvider` |

**1.4 Porque é que a P3 falhou.** R − perm no r1:1, 20 execuções (IC 95 % t; na `porta-d1` o critério formal usou bootstrap sobre 4 unidades):
| Onde se mediu | Δacc (pp) | Δfid (pp) |
|---|---|---|
| H (75 ou 225 linhas; árvore ajustada em 75 % do treino) | +0,87 [−2,45; +4,18] | +1,64 [−2,01; +5,30] |
| Teste (100 ou 300 linhas; treino completo), **só descritivo** | +5,93 [+3,80; +8,07] | +5,28 [+3,44; +7,13] |

- Potência: com 20 execuções, um efeito real de 2 pp nas duas métricas seria detetado em 14–23 % (H de 75 ou 225 linhas), só neste contraste.
- **O ruído não explica tudo.** A diferença entre H e teste (≈ 5 pp em acc) é ≈ 2,8 erros-padrão. H também treina com menos dados e com
  outro oráculo, e a única configuração negativa é a mais pequena (n=400, K=3). O efeito pode depender do tamanho do treino.
- O resultado no teste foi visto depois da falha. Motiva este estudo, mas **não** o substitui nem conta como confirmação.

**1.5 Em uso normal a ontologia permutada não passaria.** A P3 ajusta os controlos mesmo quando não são elegíveis. O alinhamento z dá
≥ 26 com os grupos certos e < 2 em todas as permutadas testadas (10/10 históricas, 30/30 acopladas).

## 2. Pergunta e contraste primário único
**R(TO) com a ontologia certa − R(TO) com a ontologia permutada acoplada.** Por execução, subtrai-se a média de **M = 3** permutações,
para que uma permutação feliz não decida o resultado. O mecanismo R fica **exatamente** o da `porta-d1` (λ = 1, m-of-n conceitual alinhado),
sem nenhum parâmetro novo.

## 3. Dados
- Mesma família da `porta-d1`: 8 grupos × 5 features, x = z_g + 0,7·ε, s = Σ_{g<4} w_g z_g, 3 % de rótulos trocados.
- n ∈ {400, 1200} × r ∈ {1, 4} × K ∈ {2, 3} = 8 configurações × **10 seeds novas (5001–5010)** = **80 execuções**. As seeds 201–205 não se reutilizam.
- **Avaliação em amostra independente de 5000 linhas** da mesma população (mesmos w). Num sintético os dados não faltam: isto dispensa a
  reserva H e a CV, deixa a árvore usar o treino inteiro e torna o ruído de avaliação pequeno (≈ 0,8 pp por execução, contra ≈ 5 pp em H).
- Limiares das classes: quantis **populacionais** de s (s ~ N(0, |w|²)), para a amostra de avaliação não influenciar o treino.
- Oráculo O2, treinado só no treino e congelado; é o mesmo para todos os braços da execução.

## 4. Braços
| Braço | Papel |
|---|---|
| `r_to` | mecanismo com a ontologia certa |
| `r_to_permc` × 3 | **controlo primário**: permutação acoplada, retenção ≤ acaso |
| `to` | secundário: ganho sobre o Original equivalente |
| `r_to_randc` | secundário: composição e rótulos aleatórios independentes |
| `r_to_conv` | secundário: engenharia convencional (agrupamento por correlação, sem ontologia) |

MLP, C4.5 e o Original não mudam. Reporta-se também o nº de nós.

## 5. Análise (fixa)
- **Unidade de inferência = execução.** Cada seed gera pesos w e dados novos, ou seja, é um dataset independente. As 8 configurações são
  estratos com peso igual.
- **P3-v2 suportada** ⇔ limite inferior unilateral a 95 % > 0 em Δacc **e** em Δfid (média estratificada; t com erro-padrão estratificado,
  72 graus de liberdade). Como as duas são exigidas, não há correção de multiplicidade.
- **Efeito mínimo de interesse: 2 pp.**
- **Secundários, por ordem fixa** (cada um só se testa se o anterior passar): − `to`; − `r_to_randc`; − `r_to_conv`.
- **Descritivos:** por r, por n (verifica a hipótese da §1.4 sobre o tamanho), por K, z dos controlos, nós.

**Potência** (simulação; DP de ajuste = o mais alto observado, 4,1 pp em acc e 6,1 em fid; correlação 0,53):
| Efeito real nas duas métricas | 40 exec. | 60 | **80** | 120 |
|---|---|---|---|---|
| 2,0 pp | 0,61 | 0,78 | **0,88** | 0,97 |
| 2,5 pp | 0,79 | 0,92 | **0,97** | 1,00 |
| 3,0 pp | 0,91 | 0,98 | **1,00** | 1,00 |

A tabela usou 2000 linhas de avaliação e uma só permutação; com 5000 linhas e M = 3, a potência não deve ser inferior.

## 6. Consequências (fixas)
| Resultado | Consequência |
|---|---|
| Suportada, com médias ≥ 2 pp | O mecanismo distingue a ontologia certa. A 4.1-c avança com 1b e 3b, com a permutação acoplada como controlo obrigatório |
| Suportada, com alguma média < 2 pp | Efeito real mas pequeno: 3b antes de 1b, e decisão conjunta sobre 1b |
| Não suportada, com limite superior < 2 pp em alguma métrica | O mecanismo não tem especificidade relevante: 1b e 3b ficam suspensas; só 3a avança |
| Não suportada, sem excluir 2 pp | Inconclusivo. Reporta-se assim. **Não** se acrescentam seeds |

Se `r_to_conv` igualar `r_to`, diz-se. É até o esperado aqui, porque os grupos do sintético se descobrem pela correlação. Esse resultado
não invalida a P3-v2, mas impede afirmar que a ontologia supera a engenharia convencional.

## 7. Limites e proibições
- Mostra se o mecanismo funciona **quando a ontologia é a estrutura real**. Não mostra ganho em dados reais (P4), nem superioridade global.
- Não se mudam parâmetros, seeds, configurações nem critérios depois de ver resultados. Sem análises intermédias. UCI intocadas.
- Execução que falhe: repete-se igual; se voltar a falhar, reporta-se e conta como em falta, sem substituição.
- **Custo medido** (seed 5999, fora da contagem, 2 execuções em paralelo; só se leram tempos): n=400, r=1, K=2: 7,4 min de CPU; n=1200, r=1,
  K=3: 10,3 min. Extrapolado às 80 execuções: **≈ 12 h de CPU, ≈ 3–4 h de relógio com 4 processos**. Lançar só com luz verde do utilizador,
  depois de fechada e analisada a campanha 4.1-b.

## 8. Decisões para aprovar
- **P3v2-a.** Contraste primário único contra a permutação **acoplada**, média de 3.
- **P3v2-b.** Avaliação em 5000 linhas independentes em vez de H ou CV.
- **P3v2-c.** Execução como unidade de inferência no sintético (80, em 8 estratos), em vez de 4 médias.
- **P3v2-d.** Efeito mínimo de interesse de 2 pp e a tabela de consequências da §6.
- **P3v2-e.** Substituir `r_to_rand` por `r_to_randc` e acrescentar `r_to_conv`.

## 9. Esclarecimentos de implementação (fixados antes de qualquer execução contada)
1. **Tamanho do treino.** O treino tem 0,75·n linhas (300 ou 900), o mesmo do ajuste completo da `porta-d1`, para as configurações
   significarem o mesmo. As 5000 linhas de avaliação são geradas à parte.
2. **Independência entre execuções.** No gerador da `porta-d1`, configurações com a mesma seed e o mesmo n partilhavam dados e pesos w.
   Aqui a sequência aleatória depende da seed **e** da configuração, como a P3v2-c exige.
3. **`r_to_conv`.** Os grupos descobertos por correlação no treino entram no **mesmo** mecanismo R que os da ontologia. É a versão mais
   exigente do controlo: só a origem dos grupos muda.
4. **Seeds dos controlos:** derivadas da seed e da configuração. Um controlo inválido faz falhar a execução, à vista.
5. **Relatório.** Com menos de 80 execuções, `report_p3_v2` lista as que faltam e não calcula nenhum resultado.
6. **Dependência restante.** Execuções com a mesma seed em configurações diferentes usam a mesma seed no MLP e nas árvores, mas dados diferentes.
