# Proposta v3.4.3 — folhas lineares MDL em dados desequilibrados (PROPOSTA, não aplicada)

**Estado:** diagnóstico DEV em dados sintéticos + proposta. **Nada foi alterado no núcleo científico.**
- O `SparseLeafMDL`, a porta D1 e as constantes da v3.4.2 estão intactos.
- Uma alteração exige uma emenda pré-registada (v3.4.3) e aplica-se por igual a O_soft+LL e ao AS-TREPAN (camada não ontológica).

## 1. Sintoma (GUI no Windows, dataset do utilizador)
- Dataset desequilibrado 4,4:1, 90 atributos / 132 colunas EC11, Oracle `factory`, seed 42.
- O Original tem 39 nós e BA 63,1 %; o O_soft+LL / AS-TREPAN tem 7 nós e BA 55,4 %.
- A porta rejeitou o AS-TREPAN (LCB −0,0319), por isso a saída é o O_soft+LL.

## 2. Onde acontece (reproduzido em sintéticos genéricos)
- **Dados:** 1200 linhas, 4,4:1, 40 numéricos + 8 nominais (64 colunas EC11).
- **Configuração:** científica completa (`as_trepan_config`).
- **Método:** as variantes do invólucro foram ajustadas sobre a **mesma** árvore O_soft do braço `o_soft_ll`, com o mesmo oráculo congelado, e avaliadas no mesmo teste.
- **Configurações:** 6 desequilibradas (seeds 42, 7, 11, 123; separabilidade 1,5 e 2,2) e 2 de controlo equilibradas (1:1).

Conclusão: a queda dá-se na **poda MDL do `SparseLeafMDL`**, não no O_soft nem no Original.
- O O_soft melhora ou iguala o Original em 5 das 6 configurações desequilibradas.
- A poda troca subárvores, incluindo as que isolam a classe minoritária, por folhas lineares com k ≤ 2 variáveis.
- Essas folhas minimizam a entropia cruzada **suave** às probabilidades do oráculo: as probabilidades ficam calibradas, mas o argmax quase nunca escolhe a minoritária.
- Exemplos: seed 42 / sep. 1,5 passa de 27 nós e BA 0,780 para 7 nós e BA 0,676; seed 7 / sep. 1,5 passa de 19 nós e BA 0,827 para 9 nós e BA 0,716.

Médias das diferenças, em pontos percentuais:

| variante | desequilibrados: Δacc / ΔBA / Δfid vs O_soft | vs v3.4.2 (Δacc / ΔBA / Δfid) | equilibrados: idêntico à v3.4.2? |
|---|---|---|---|
| v3.4.2 (atual) | −2,39 / −4,53 / −1,72 | — | — |
| sem poda MDL (só as folhas existentes podem ficar lineares) | −0,50 / −1,37 / −0,17 | **+1,89 / +3,16 / +1,56** | não (0/2) |
| guarda argmax (poda só se a folha linear, fora da dobra, concordar com o argmax do oráculo ≥ subárvore) | −0,89 / −2,22 / −0,22 | +1,50 / +2,31 / +1,50 | não (0/2) |
| entropia cruzada ponderada por classe (só se desequilíbrio ≥ 3) | −1,39 / **+1,15** / −1,94 | +1,00 / +5,68 / **−0,22** | sim (2/2) |
| folhas lineares DESLIGADAS se desequilíbrio ≥ 3 (= O_soft) | 0 / 0 / 0 | **+2,39 / +4,53 / +1,72** | sim, por construção |

Leitura:
- A ponderação por classe sobe a BA, mas desce a accuracy e a fidelidade face ao O_soft. Pelo `CLAUDE.md` isso é um **compromisso** (`TRADEOFF`), não uma correção. A accuracy é a métrica principal e a BA é complementar.
- As variantes que **melhoram ao mesmo tempo** accuracy, BA e fidelidade face à v3.4.2 são «sem poda» e «LL desligada se ≥ 3:1».

## 3. Proposta (agnóstica; a decidir antes de qualquer alteração)
**Regra:** «desequilíbrio do treino» = razão maioritária/minoritária das classes **previstas pelo oráculo** nas linhas reais de treino da árvore.
- O invólucro continua a nunca ver rótulos reais.
- É uma propriedade dos dados, igual para qualquer dataset; o limiar 3 é o mesmo do `factory_balanced`.

| opção | regra | efeito nos dados equilibrados |
|---|---|---|
| **B (recomendada)** | se desequilíbrio ≥ 3: sem folhas lineares (O_soft+LL ≡ O_soft; AS-TREPAN ≡ R+cm com porta D1 contra O_soft) | nenhum (idêntico à v3.4.2) |
| A | se desequilíbrio ≥ 3: sem poda MDL (as folhas da árvore podem ficar lineares; nenhuma subárvore é substituída) | nenhum |
| C | entropia cruzada ponderada por classe | nenhum, mas é um `TRADEOFF` em accuracy/fidelidade — não recomendada |

- **Porta D1:** **não** mudar o critério (Δacc + Δfid). Usar BA na porta trocaria a métrica principal pela complementar, contra o `CLAUDE.md`. A BA continua reportada ao lado.
- **Campanha DEV:** os 4 datasets DEV estão abaixo de 3:1 (breast_cancer ≈ 1,7:1). Por isso as 20 unidades v3.4.2 ficam **idênticas por construção** com A ou B. Isto verifica-se com a equivalência exata, sem nova campanha.
- **Evidência:** só sintéticos (6 configurações) → `observed_only`. A confirmação vem dos datasets CONFIRM desequilibrados, que não podem ser usados para escolher entre A/B/C.

## 4. O que fica para a decisão do utilizador
1. Escolher A, B ou C (ou nenhuma).
2. Aprovar a emenda pré-registada `EMENDA_V34_3.md`, com a regra, o limiar 3 e o teste de equivalência nos 20 brutos DEV.
3. Confirmar que a porta D1 fica como está.
