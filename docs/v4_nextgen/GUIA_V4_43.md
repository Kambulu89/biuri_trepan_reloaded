# Modo «Trepan-Reloaded (v4)» na GUI — guia e limites (Fase 4.3)

## Como usar
1. Carregar dados. A ontologia só é obrigatória para as opções com OWL.
2. Em «Modo de execução», escolher **Trepan-Reloaded (v4)**. O Oracle passa a `optimized_acc` (o da campanha 4.2); pode mudar-se.
3. Treinar. O modo por omissão da aplicação, o v3.4.3 e os baselines não mudam.

| Opção (desligada por omissão) | O que faz | Atenção |
|---|---|---|
| Cortes com OWL (3b) | árvore extra com cortes dentro do mesmo conceito OWL | na 4.2 perdeu fidelidade nos dados reais; é a única parte ontológica do modo |
| Professor híbrido | outro Oracle (`WeightedHybridOracle`) | experimento separado; a Fidelity é ao SEU Oracle |
| AS-ancorado | corrige folhas pouco seguras com rótulos reais do treino | experimento separado, fora da hierarquia; β₀ pode ser 0 |
| Conjuntos conformais | classes plausíveis por folha, cobertura pretendida de 90% do rótulo real | treina mais um MLP e uma árvore; não muda previsões |
| Enriquecimento semântico | diagnóstico no treino | o Oracle não muda neste modo |

Os botões «Contrafactuais» e «Explicações naturais» funcionam neste modo e no AS-TREPAN v3.4.3.

## O que se pode afirmar
- A base v4 (GMM + cortes oblíquos + folhas v2) **não usa a ontologia**. O nome é um rótulo visual. O ganho dela não é um ganho ontológico.
- Parte ontológica = `v4 + OWL − base v4`, sempre reportada à parte.
- Uma execução na GUI é uma partição e uma seed: `observed_only`.
- Os contrafactuais explicam a árvore, não o mundo. A concordância do Oracle aparece ao lado e pode ser baixa.

## Limites conhecidos
- **Conformal:** com poucas linhas de calibração, ou folhas demasiado confiantes, os conjuntos podem ter todas as classes. A GUI diz então que não têm
  utilidade nessa execução.
- **Contrafactuais:** o estado «valor ausente» nunca muda; em dados com muitos ausentes há instâncias sem contrafactual. As variáveis imutáveis lêem-se da
  anotação `immutable = true` na OWL ou do campo do painel.
- **OWL:** só restringem os axiomas que a própria instância cumpre (mundo aberto).
- «Gerar explicação», «Melhorar surrogate» e «Exportar resultados» continuam a exigir o modo interativo.

## Onde está
`core/reloaded_v4.py` (executor), `core/v4/{calibration_unit,leaf_conformal,anchored,natural_explanations,owl_counterfactuals}.py`,
`gui/reloaded_v4_mode.py`. Testes: `tests/test_v4_43_product.py`, `tests/test_gui_reloaded_v4.py`. Plano: `PLANO_TECNICO_V4_43.md`.
