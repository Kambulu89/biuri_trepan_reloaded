"""Manifest v2 — Fase 3a: braços ``O_T`` / ``O_T,tuned`` e procedimento de avaliação externa (§9).

Dataset-agnóstico: só recebe matrizes, um oráculo (professor T) e fábricas/callables; nada depende da identidade do dataset.

Braços (Nível 1, mesmo professor T e mesmo orçamento total de linhas consultadas):
  * ``O_T``        — TREPAN Original equivalente (≡ Reloaded λ=0, contrato EQ) sobre a MESMA representação que o Reloaded.
  * ``O_T,tuned``  — Original com N ajustes λ=0 (variantes da semente do fluxo de consultas; configuração científica inalterada), com o orçamento
                     igualado ao do Reloaded em LINHAS TOTAIS consultadas (seletor + ajuste final), não em nº de ajustes.
  * ``R``          — Reloaded escolhido pelo seletor (só dados de desenvolvimento) ou o Original equivalente se espelhado/insuficiente.
  * ``C4.5``       — externo, só relato (callable fornecido pelo chamador, treinado só no desenvolvimento).

O conjunto de teste só aparece em ``evaluate_unit`` DEPOIS de a seleção e todos os ajustes finais estarem fechados.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from core.oracle_cache import CachedOracle
from core.reloaded_lambda_stage import LambdaStageConfig, run_lambda_stage, stratified_folds
from core.reloaded_selector import (
    STATUS_SELECTED, SelectorConfig, SelectionResult, _stratified_split, evaluate_external, select_reloaded_config,
)

PROTOCOL_VERSION = "3b.1"
SEED_BLOCKS = {"dev_already_observed": (42, 7, 123, 2024, 11), "metric_validation_SC": (3001, 3030), "confirmatory": (4001, 4030)}


def rows_of(model) -> int:
    """Linhas realmente consultadas ao oráculo num ajuste (contabilidade do próprio modelo; nunca omitida).

    Reloaded: ``oracle_accounting_['total_oracle_samples']`` (porção Original + tentativa semântica − reutilizadas). Original: ``oracle_query_count_``.
    """
    acc = getattr(model, "oracle_accounting_", None)
    if isinstance(acc, Mapping) and acc.get("total_oracle_samples") is not None:
        return int(acc["total_oracle_samples"])
    return int(getattr(model, "oracle_query_count_", 0) or 0)


def rows_breakdown(model) -> Dict[str, Any]:
    """Decomposição do consumo por origem (para a pergunta «porque consome o Reloaded ≈ 4,2× mais por ajuste?»)."""
    acc = getattr(model, "oracle_accounting_", None)
    if not isinstance(acc, Mapping):
        return {"total": rows_of(model), "original_portion": rows_of(model), "semantic_portion": 0, "reused": 0}
    return {"total": int(acc.get("total_oracle_samples", 0)), "original_portion": int(acc.get("original_oracle_samples", 0)),
            "semantic_portion": int(acc.get("semantic_oracle_samples", 0)), "reused": int(acc.get("reused_oracle_samples", 0)),
            "state": acc.get("ontology_state"), "mirror_applied": bool(acc.get("mirror_applied", False)),
            "semantic_by_method": acc.get("semantic_attempt")}


def complexity_of(model) -> Dict[str, Any]:
    """Complexidade do modelo final (só relato): nós internos, folhas, profundidade e literais por regra (soma dos literais das condições)."""
    out: Dict[str, Any] = {}
    try:
        leaves = int(model.get_n_leaves())
        out.update(leaves=leaves, internal_nodes=leaves - 1, depth=int(model.get_depth()))
        rules = model.export_rules()
        out["rule_literals"] = int(sum(len(r["conditions"]) for r in rules))
        out["rules"] = len(rules)
    except Exception as exc:                     # modelo sem a API de árvore: relata a ausência, não inventa
        out["unavailable"] = repr(exc)[:120]
    return out


def array_digest(a) -> str:
    x = np.ascontiguousarray(np.asarray(a, dtype=float))
    return hashlib.sha256(str(x.shape).encode() + x.tobytes()).hexdigest()


@dataclass
class TunedOriginalResult:
    model: Any
    chosen_seed: int
    n_variants: int
    rows_selection_stage: int
    rows_final_fit: int
    budget_rows: int
    rows_total: int
    overshoot: int
    variants: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "model"}
        return d


def fit_original_T(X, oracle, *, base_params: Mapping[str, Any], feature_names: Optional[Sequence[str]] = None, random_state: Optional[int] = None):
    """Braço ``O_T``: Original canónico com o professor T. Devolve (modelo, linhas consultadas)."""
    from core.trepan_original import TrepanOriginalClassifier

    params = dict(base_params)
    if random_state is not None:
        params["random_state"] = int(random_state)
    m = TrepanOriginalClassifier(**params)
    m.fit(np.asarray(X, dtype=float), oracle=oracle, feature_names=feature_names)
    return m, rows_of(m)


def fit_original_tuned_equal_rows(
    X_dev, y_dev, oracle, *, budget_rows: int, base_params: Mapping[str, Any], feature_names: Optional[Sequence[str]] = None,
    oracle_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None, selection_fraction: float = 0.30, split_seed: int = 42,
    final_rows_reserved: Optional[int] = None, max_variants: int = 64,
) -> TunedOriginalResult:
    """Braço ``O_T,tuned`` com orçamento igualado em LINHAS TOTAIS consultadas (Manifest v2 §2, revisão aprovada).

    Variantes = sementes do fluxo de consultas (λ=0; nenhuma alteração à configuração científica congelada). Cada variante é ajustada na partição de
    ajuste (oráculo aninhado se ``oracle_factory``) e avaliada na partição de seleção (mesma partição do seletor para o mesmo ``split_seed``);
    escolhe-se por (acurácia real + fidelidade) máxima, depois menos nós, depois a semente mais antiga. A escolhida é reajustada em todo o
    desenvolvimento com o oráculo final. O orçamento ``budget_rows`` inclui o ajuste final; uma variante só começa se o custo acumulado mais o maior
    custo observado couber no orçamento (``overshoot`` regista qualquer excesso, que deve ser 0).
    """
    from core.trepan_original import TrepanOriginalClassifier

    X = np.asarray(X_dev, dtype=float)
    y = np.asarray(y_dev)
    base = dict(base_params)
    base_seed = int(base.get("random_state", 42))
    fit_idx, sel_idx = _stratified_split(y, selection_fraction, split_seed)
    Xf, Xs, yf, ys = X[fit_idx], X[sel_idx], y[fit_idx], y[sel_idx]
    nested = oracle_factory(Xf, yf) if oracle_factory is not None else oracle
    y_or_sel = np.asarray(nested.predict(Xs))

    # reserva do ajuste final (custo observado de um ajuste completo do Original de referência, se não for dado)
    if final_rows_reserved is None:
        ref, final_rows_reserved = fit_original_T(X, oracle, base_params=base, feature_names=feature_names, random_state=base_seed)
    remaining = int(budget_rows) - int(final_rows_reserved)
    variants: List[Dict[str, Any]] = []
    spent = 0
    worst = 0
    k = 0
    while k < max_variants:
        if k > 0 and spent + worst > remaining:
            break
        if k == 0 and remaining <= 0:
            break
        seed = base_seed + k
        m = TrepanOriginalClassifier(**dict(base, random_state=seed))
        m.fit(Xf, oracle=nested, feature_names=feature_names)
        r = rows_of(m)
        spent += r
        worst = max(worst, r)
        p = m.predict(Xs)
        acc, fid = float(np.mean(p == ys)), float(np.mean(p == y_or_sel))
        variants.append({"seed": seed, "rows": r, "acc_sel": acc, "fid_sel": fid, "n_nodes": int(getattr(m, "node_count_", 0) or 0)})
        k += 1
    if not variants:        # orçamento inferior ao ajuste final: sem ajuste; devolve o próprio O_T
        best_seed = base_seed
    else:
        best = min(variants, key=lambda v: (-(v["acc_sel"] + v["fid_sel"]), v["n_nodes"], v["seed"]))
        best_seed = best["seed"]
    model, final_rows = fit_original_T(X, oracle, base_params=base, feature_names=feature_names, random_state=best_seed)
    total = spent + final_rows
    return TunedOriginalResult(model=model, chosen_seed=best_seed, n_variants=len(variants), rows_selection_stage=spent, rows_final_fit=final_rows,
                               budget_rows=int(budget_rows), rows_total=total, overshoot=max(0, total - int(budget_rows)), variants=variants)


def fit_original_tuned_crossfit_equal_rows(
    X_dev, y_dev, oracle, *, budget_rows: int, k_used: int, base_params: Mapping[str, Any], feature_names: Optional[Sequence[str]] = None,
    oracle_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None, k_folds: int = 3, fold_seed: int = 42,
    final_rows_reserved: Optional[int] = None, max_variants: int = 64, use_cache: bool = True,
) -> TunedOriginalResult:
    """``O_T,tuned`` da Fase 3b: variantes (sementes do fluxo de consultas, λ=0) avaliadas por **cross-fit nas MESMAS dobras do estágio Λ**
    (``k_used`` primeiras de ``k_folds``), com o oráculo aninhado por dobra e uma cache exata por dobra partilhada pelas variantes; orçamento igualado em
    **linhas FÍSICAS** totais ao do Reloaded (``budget_rows``). Só relata Original (λ=0); a cache NÃO usa o contrato argmax (o Original só chama ``predict``)."""
    from core.trepan_original import TrepanOriginalClassifier

    X = np.asarray(X_dev, dtype=float)
    y = np.asarray(y_dev)
    base = dict(base_params)
    base_seed = int(base.get("random_state", 42))
    folds = stratified_folds(y, int(k_folds), fold_seed)[: int(k_used)]
    fold_data = []
    for held in folds:
        mask = np.ones(len(y), dtype=bool)
        mask[held] = False
        Xf, yf = X[mask], y[mask]
        nested = oracle_factory(Xf, yf) if oracle_factory is not None else oracle
        cached = CachedOracle(nested, use_argmax_contract=False) if use_cache else nested
        fold_data.append({"Xf": Xf, "Xs": X[held], "ys": y[held], "oracle": cached, "yo": None})
    if final_rows_reserved is None:
        _, final_rows_reserved = fit_original_T(X, oracle, base_params=base, feature_names=feature_names, random_state=base_seed)

    def phys() -> int:
        return int(sum(f["oracle"].stats["physical_rows"] for f in fold_data)) if use_cache else int(sum(f.get("rows", 0) for f in fold_data))

    remaining = int(budget_rows) - int(final_rows_reserved)
    variants: List[Dict[str, Any]] = []
    worst, k = 0, 0
    while k < max_variants:
        if (k > 0 and phys() + worst > remaining) or (k == 0 and remaining <= 0):
            break
        seed = base_seed + k
        before = phys()
        ys_all, yo_all, p_all, nodes = [], [], [], []
        for fd in fold_data:
            m = TrepanOriginalClassifier(**dict(base, random_state=seed))
            m.fit(fd["Xf"], oracle=fd["oracle"], feature_names=feature_names)
            if not use_cache:
                fd["rows"] = fd.get("rows", 0) + rows_of(m)
            if fd["yo"] is None:                       # rótulos do oráculo aninhado na partição retida: uma vez por dobra (contam na cache)
                fd["yo"] = np.asarray(fd["oracle"].predict(fd["Xs"]))
                if not use_cache:
                    fd["rows"] += len(fd["Xs"])
            ys_all.append(fd["ys"]); yo_all.append(fd["yo"]); p_all.append(m.predict(fd["Xs"])); nodes.append(int(getattr(m, "node_count_", 0) or 0))
        yt, yo, pr = np.concatenate(ys_all), np.concatenate(yo_all), np.concatenate(p_all)
        cost = phys() - before
        worst = max(worst, cost)
        variants.append({"seed": seed, "rows": int(cost), "acc_sel": float(np.mean(pr == yt)), "fid_sel": float(np.mean(pr == yo)), "n_nodes": int(np.mean(nodes))})
        k += 1
    spent = phys()
    if not variants:
        best_seed = base_seed
    else:
        best = min(variants, key=lambda v: (-(v["acc_sel"] + v["fid_sel"]), v["n_nodes"], v["seed"]))
        best_seed = best["seed"]
    model, final_rows = fit_original_T(X, oracle, base_params=base, feature_names=feature_names, random_state=best_seed)
    total = spent + final_rows
    res = TunedOriginalResult(model=model, chosen_seed=best_seed, n_variants=len(variants), rows_selection_stage=spent, rows_final_fit=final_rows,
                              budget_rows=int(budget_rows), rows_total=total, overshoot=max(0, total - int(budget_rows)), variants=variants)
    res.cache_summaries = [f["oracle"].summary() for f in fold_data] if use_cache else []
    return res


def _fit_reloaded(X, oracle, *, base_params, reloaded_params, reloaded_fit_kwargs, feature_names, chosen_params):
    from core.trepan_reloaded_historical import TrepanReloadedClassifier

    rp = {k: v for k, v in dict(reloaded_params or {}).items() if k not in ("semantic_lambda", "semantic_calibration", "semantic_lambda_schedule", "semantic_lambda_gamma")}
    m = TrepanReloadedClassifier(**dict(base_params), **rp, **dict(chosen_params))
    m.fit(np.asarray(X, dtype=float), oracle=oracle, feature_names=feature_names, **dict(reloaded_fit_kwargs or {}))
    return m


def evaluate_unit(
    *,
    X_dev, y_dev, X_test, y_test,
    oracle_final,
    y_oracle_test_teacher: Sequence,
    y_oracle_test_frozen_mlp: Optional[Sequence] = None,
    oracle_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    feature_names: Optional[Sequence[str]] = None,
    base_params: Mapping[str, Any],
    reloaded_params: Optional[Mapping[str, Any]] = None,
    reloaded_fit_kwargs: Optional[Mapping[str, Any]] = None,
    config: LambdaStageConfig = LambdaStageConfig(),
    c45_test_predict: Optional[Callable[[], Sequence]] = None,
    historical_original_test_predict: Optional[Callable[[], Sequence]] = None,
    dev_ids: Optional[Sequence] = None, test_ids: Optional[Sequence] = None,
    n_bootstrap: int = 1000, random_state: int = 42,
) -> Dict[str, Any]:
    """Procedimento exato do Manifest v2 §9 para UMA unidade (dobra externa).

    1. verifica a disjunção dev/teste (ids, se dados) e fixa ``hash(teste)``; 2. o ``oracle_final`` (professor T, treinado só no desenvolvimento) e a
    fábrica aninhada vêm de fora; 3. o seletor corre SÓ com o desenvolvimento; 4. refaz-se em todo o desenvolvimento o candidato escolhido (ou o Original
    equivalente, se espelhado/insuficiente), ``O_T`` e ``O_T,tuned`` (orçamento igual em linhas totais), e o C4.5 (callable do chamador); 5. só agora se
    prevê o teste; 6. ``evaluate_external`` (R vs O_T, R vs O_T,tuned, O_T,tuned vs O_T) com a fidelidade face ao professor e, se dada, ao MLP congelado.
    """
    if dev_ids is not None and test_ids is not None and (set(map(int, dev_ids)) & set(map(int, test_ids))):
        raise ValueError("dev e teste partilham linhas: violação do protocolo (teste nunca na seleção/ajuste)")
    Xd, yd = np.asarray(X_dev, dtype=float), np.asarray(y_dev)
    test_hash = array_digest(X_test)                       # fixado ANTES de qualquer ajuste (prova de que o teste não foi alterado/usado)

    # O_T final primeiro (a sua contabilidade é o q_O da unidade); sem cache: o Original só chama ``predict`` (a cache nada lhe pouparia)
    o_t, rows_o_t = fit_original_T(Xd, oracle_final, base_params=base_params, feature_names=feature_names)

    stage = run_lambda_stage(
        Xd, yd, oracle_final, feature_names=feature_names, base_params=dict(base_params), reloaded_fit_kwargs=reloaded_fit_kwargs,
        reloaded_params=reloaded_params, oracle_factory=oracle_factory, original_final_rows=rows_o_t, config=config)
    sel: SelectionResult = stage.selection

    mirrored = sel.status != STATUS_SELECTED
    r_cache_summary = None
    if mirrored:
        r_model, rows_r_final = o_t, rows_o_t              # R = Original equivalente (λ=0); EQ: previsões, regras e consultas idênticas
    else:
        r_oracle = CachedOracle(oracle_final) if config.use_cache else oracle_final
        r_model = _fit_reloaded(Xd, r_oracle, base_params=base_params, reloaded_params=reloaded_params, reloaded_fit_kwargs=reloaded_fit_kwargs,
                                feature_names=feature_names, chosen_params=sel.chosen_params)
        if config.use_cache:
            r_cache_summary = r_oracle.summary()
            rows_r_final = int(r_cache_summary["physical_rows"])
        else:
            rows_r_final = rows_of(r_model)
    rows_R_total = int(stage.accounting["physical_rows"]) + int(rows_r_final)

    tuned = fit_original_tuned_crossfit_equal_rows(
        Xd, yd, oracle_final, budget_rows=rows_R_total, k_used=int(stage.accounting["k_used"]), k_folds=int(config.k_folds),
        fold_seed=int(config.selector.random_state), base_params=base_params, feature_names=feature_names, oracle_factory=oracle_factory,
        final_rows_reserved=rows_o_t, use_cache=config.use_cache)

    # ---- a partir daqui o teste é aberto (só previsão e relato) ----
    Xt, yt = np.asarray(X_test, dtype=float), np.asarray(y_test)
    assert array_digest(Xt) == test_hash
    y_teacher = np.asarray(y_oracle_test_teacher)
    p_O, p_R, p_T = o_t.predict(Xt), r_model.predict(Xt), tuned.model.predict(Xt)
    p_c45 = np.asarray(c45_test_predict()) if c45_test_predict is not None else None
    kw = dict(alpha=config.selector.alpha, n_bootstrap=n_bootstrap, random_state=random_state)
    ext_R_vs_O = evaluate_external(y_true=yt, y_oracle=y_teacher, original_pred=p_O, reloaded_pred=p_R, c45_pred=p_c45, selection=sel, **kw)
    ext_R_vs_T = evaluate_external(y_true=yt, y_oracle=y_teacher, original_pred=p_T, reloaded_pred=p_R, selection=sel, **kw)
    ext_T_vs_O = evaluate_external(y_true=yt, y_oracle=y_teacher, original_pred=p_O, reloaded_pred=p_T, **kw)
    out: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION, "test_used_for_selection": False, "test_hash": test_hash, "n_dev": int(len(Xd)), "n_test": int(len(Xt)),
        "disjointness_checked_by_ids": dev_ids is not None and test_ids is not None,
        "selection": {"status": sel.status, "chosen": sel.chosen, "chosen_params": sel.chosen_params, "oracle_nested": sel.oracle_nested,
                      "n_selection_rows": sel.n_selection_rows, "oracle_label_agreement_selection": sel.oracle_label_agreement_selection},
        "mirrored": bool(mirrored),
        "lambda_stage": stage.accounting, "lambda_stage_folds": stage.folds, "R_final_cache": r_cache_summary,
        "rows": {"selector": int(stage.accounting["physical_rows"]), "final_O_T": int(rows_o_t), "final_R": int(rows_r_final), "R_total": rows_R_total,
                 "O_T_tuned_total": int(tuned.rows_total), "O_T_tuned_overshoot": int(tuned.overshoot), "O_T_tuned_variants": tuned.n_variants,
                 "ratio_final_R_over_final_O": (rows_r_final / rows_o_t) if rows_o_t else None, "R_breakdown": rows_breakdown(r_model),
                 "R_total_over_target_28_qO": (rows_R_total / stage.accounting["target_28_qO"]) if stage.accounting["target_28_qO"] else None},
        "O_T_tuned": {k: v for k, v in tuned.to_dict().items() if k != "variants"},
        "complexity": {"O_T": complexity_of(o_t), "O_T_tuned": complexity_of(tuned.model), "R": complexity_of(r_model)},
        "level1_R_vs_O_T": ext_R_vs_O, "level1_R_vs_O_T_tuned": ext_R_vs_T, "O_T_tuned_vs_O_T": ext_T_vs_O,
    }
    if y_oracle_test_frozen_mlp is not None:
        ym = np.asarray(y_oracle_test_frozen_mlp)
        out["fidelity_to_frozen_mlp"] = {"O_T": float(np.mean(p_O == ym)), "O_T_tuned": float(np.mean(p_T == ym)), "R": float(np.mean(p_R == ym)),
                                         **({"C45": float(np.mean(p_c45 == ym))} if p_c45 is not None else {})}
    if historical_original_test_predict is not None:
        ph = np.asarray(historical_original_test_predict())
        out["historical_original"] = {"accuracy": float(np.mean(ph == yt)), "fidelity_teacher": float(np.mean(ph == y_teacher)),
                                      **({"fidelity_frozen_mlp": float(np.mean(ph == np.asarray(y_oracle_test_frozen_mlp)))} if y_oracle_test_frozen_mlp is not None else {})}
    return out


__all__ = ["PROTOCOL_VERSION", "SEED_BLOCKS", "rows_of", "rows_breakdown", "array_digest", "complexity_of", "fit_original_T", "fit_original_tuned_equal_rows",
           "evaluate_unit", "TunedOriginalResult", "fit_original_tuned_crossfit_equal_rows"]
