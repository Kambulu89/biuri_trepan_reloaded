# Decisão pós-campanha 4.1-a (2026-12-21)

- Regra do pré-registo §4: «Q2 suportada no real para algum x ⇒ O_manifold = TO + x passa a base de 4.1-b». Q2 foi suportada no real para
  os dois amostradores; o pré-registo não fixava o desempate.
- **Decisão do utilizador: base `O_manifold` = TO + GMM** (`AS4Options(sampler="gmm")`, `gmm_max_components = 5`, `manifold_min_rows = 20`).
  Fundamento apresentado: maior ganho em H nas duas métricas no real (Δacc +1,61; Δfid +2,19 [+0,21; +4,27]).
- A regra O_sel41 (C1) **não** é adotada tal como está (Q3 não suportada; escolhe TO em 55/60 execuções).
- Estado: DEV, observed_only (4 unidades reais). Trilha AS: nenhum ganho atribuído à ontologia. Unidades UCI intocadas.
