# AS-TREPAN v4 — plano técnico da Fase 4.3 (explicações, produto e GUI)

Fase de **produto**: nenhuma campanha, nenhum resultado científico novo. O desenho vem de `PLANO_AS_TREPAN_V4.md` §4.3. Tudo é opcional e
está desligado por omissão. `core/as_trepan.py` (v3.4.3), os baselines e o TREPAN Original não se alteram.

## 1. O que se acrescenta
| Item | Ficheiro | Flag (omissão) | Muda previsões? |
|---|---|---|---|
| Base v4 no produto (`O_gmm + 3a + folhas v2`, o braço `g3a_l` da 4.2) | `core/reloaded_v4.py` | modo próprio na GUI (nunca é a omissão) | é um braço novo ao lado dos baselines |
| 3b (cortes com OWL) | `core/reloaded_v4.py` | `owl_oblique=False` | braço à parte, sempre comparado com a base v4 |
| 5b (professor híbrido) | idem + `core/v4/hybrid_teacher.py` | `hybrid_teacher=False` | experimento separado, com o seu Oracle |
| 5c (`--semantic-enrichment`) | idem + `core/semantic_enrichment.py` | `semantic_enrichment=False` | não: diagnóstico no treino; o Oracle não muda |
| 6 (AS-ancorado) | `core/v4/anchored.py` | `anchored=False`; β₀ = 0 ≡ desligado | só no resultado separado |
| 7a (conformal por folha) | `core/v4/leaf_conformal.py` | `conformal=False` | não |
| 7b (contrafactuais com OWL) | `core/v4/owl_counterfactuals.py`, função nova em `core/plausible_counterfactuals.py` | a pedido (botão) | não |
| 7c (Se–Então–Exceção) | `core/v4/natural_explanations.py` | a pedido (botão) | não |
| GUI | `ExecutionMode.TREPAN_RELOADED_V4`, «Trepan-Reloaded (v4)» | o modo por omissão continua a ser o interativo | não |

## 2. Decisões de desenho
- **D43-a, atribuição.** «Trepan-Reloaded (v4)» é só um rótulo visual. A base v4 não usa ontologia e o relatório di-lo sempre. A parte
  ontológica é apenas `v4 + OWL (3b) − base v4`. Na 4.2, a 3b falhou a não-inferioridade em fidelidade nos dados reais (F3), e a GUI avisa.
- **D43-b, conformal válido.** A árvore final é treinada em todo o treino; calibrar nela com linhas do próprio treino daria cobertura
  otimista. Por isso ajusta-se uma **unidade de calibração** (outro MLP e outra árvore v4, com orçamento fixo) só em `T \ val_fold`, e
  calibra-se em `val_fold`, folha a folha. As folhas pequenas juntam-se num grupo comum, decidido só com as linhas de ajuste. O conjunto
  devolvido junta sempre a classe prevista pela árvore final: só pode aumentar a cobertura e a previsão pontual não muda.
  Garantia: cobertura ≥ 1 − α **do rótulo real**, por grupo de folhas, em média sobre as amostras de calibração, se os dados forem
  permutáveis. A cobertura no teste é só descritiva.
- **D43-c, imutáveis na OWL.** A OWL 2 não tem «imutável». Lê-se uma anotação afirmada na propriedade (`immutable`, `isImmutable`,
  `imutavel` ou `notActionable` = `true`). Sem anotação, nada é imutável; nada se adivinha pelo nome da variável. A GUI aceita ainda uma
  lista escrita pelo utilizador.
- **D43-d, contrafactuais.** Um contrafactual muda a previsão da **árvore explicada**, parte de linhas de treino, mantém os imutáveis, não
  cria nenhuma contradição nova com a OWL e passa em `validate_counterfactual_candidate`. A concordância do Oracle reporta-se à parte. As
  colunas codificadas do mesmo atributo mudam em bloco e as variáveis discretas só tomam valores observados.
- **D43-e, Se–Então–Exceção.** O conjunto de regras é equivalente à árvore: avaliar as regras dá sempre a previsão da árvore (teste).
  Os cortes oblíquos e as folhas lineares aparecem nas unidades originais das variáveis.
- **D43-f, AS-ancorado.** Pós-ajuste, por folha: `β = β₀·n/(n+k)·(1 − margem)` se `margem < τ` e `n ≥ s_min`; senão β = 0.
  `β₀ ∈ {0; 0,25; 0,5}` escolhe-se pela accuracy na mesma unidade de calibração, com empate a favor do menor. Constantes globais, que a
  especificação v3.3 deixava em aberto: `τ = 0,5`, `s_min = 5`, `k = 10`. Sai sempre como `SEPARATE_EXPERIMENT_NOT_IN_HIERARCHY`.
- **Oracle.** No modo v4 a omissão é o O2 (`optimized_acc`), o da campanha 4.2. Os outros modos ficam como estavam.

## 3. Testes
1. `base_v4` ≡ `g3a_l` do executor da 4.2 (previsões, nós e consultas) e baselines ≡ v3.4.3.
2. Ligar qualquer opção não muda as previsões dos baselines nem da base v4.
3. 7a: cobertura em simulação ≥ 1 − α, dentro do erro; previsões iguais; o teste não entra na calibração.
4. 7b: imutáveis, intervalos e disjunções respeitados; a previsão muda mesmo; OWL real lida com o reasoner.
5. 7c: regras ≡ árvore em dados aleatórios (axiais, m-of-n, oblíquos, folhas lineares).
6. 6: β₀ = 0 ≡ árvore; fora da hierarquia; o teste não entra na escolha.
7. GUI (offscreen): fluxo completo com ARFF e OWL reais, botões ativos, textos de atribuição.
8. `check_dataset_agnosticism.py`, suíte completa e CI do Windows.
