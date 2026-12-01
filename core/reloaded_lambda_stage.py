"""Manifest v2 — Fase 3b: estágio Λ ÚNICO (cross-fit K=3, cache exata por fold, orçamento em linhas físicas).

Substitui o estágio semântico de ``tune_scientific_trepan`` (que consumia 0,39–1,55 M linhas) por uma seleção única de ``semantic_lambda`` e
``semantic_calibration`` com:
  * **cross-fit K** (por omissão 3): cada dobra treina o oráculo ANINHADO só na sua partição de ajuste (``oracle_factory``), ajusta o Original e todos os
    candidatos nela e prevê a partição retida; as previsões retidas (cada linha de desenvolvimento prevista uma vez por candidato) são agrupadas e
    decididas por ``select_from_predictions`` (porta só contra o Original; **sem C4.5**; recusa de contaminação herdada);
  * **cache exata por dobra** (``CachedOracle``): partilhada por Original e candidatos dessa dobra; ``predict`` servido de ``predict_proba`` quando o
    contrato argmax se verifica; contabilidade lógica vs física e taxa de acertos;
  * **orçamento**: referência-alvo ``28·q_O`` (relato) e limite absoluto ``b_max_rows`` (linhas FÍSICAS). K planeado de forma determinística com o custo FÍSICO
    medido da 1.ª dobra completa: maior k ≤ K com ``k·custo ≤ b_max`` (as primeiras k dobras da mesma partição); guarda dura entre dobras.

Dataset-agnóstico; o teste nunca entra (só recebe desenvolvimento).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.oracle_cache import CachedOracle
from core.reloaded_selector import (
    STATUS_INSUFFICIENT, SelectionResult, SelectorConfig, select_from_predictions,
)

STAGE_VERSION = "3b.1"


@dataclass(frozen=True)
class LambdaStageConfig:
    selector: SelectorConfig = SelectorConfig(lambdas=(0.25, 0.5, 1.0), calibrations=(None, "bounded"),
                                              schedule_candidates=(("depth_decay", 1.0, 0.7), ("coverage", 1.0, 0.7)))
    k_folds: int = 3
    b_max_rows: int = 2_000_000          # limite absoluto de segurança, em linhas FÍSICAS enviadas ao oráculo (Manifest v2 §2)
    reference_multiplier: int = 28       # referência-alvo 28·q_O (relato; não é teto rígido)
    use_cache: bool = True
    # Coerência do Pareto: 'usage_rate' (proxy histórico: taxa de uso da ontologia nos splits; omissão) ou 'sc' (Fase 3e: SC validada, exige
    # ``semantic_feature_groups`` em ``reloaded_fit_kwargs``; se z(O,D) < 2 o objetivo desliga-se e a unidade fica ONTOLOGY_NOT_ALIGNED)
    coherence_metric: str = "sc"
    # Decisão do utilizador (3e): a seleção usa m sementes de consultas por ajuste (Original e candidatos) e decide sobre a média por instância
    # (alvo: SD dentro do problema do Δ médio ≤ 1,0 pp; canónico (marginal, beam=2): m=3 ⇒ 1,03 pp [0,90; 1,16]; m=5 ⇒ 0,79 pp [0,68; 0,89]). Emenda 3f v2.1: m=3 por exequibilidade computacional.
    m_seeds: int = 3
    # Decisão 3f-A: B_max efetivo por unidade = max(b_max_rows, b_max_c·q_O); K fica fixo (3): se o custo medido não couber, reduz-se PRIMEIRO m (5→3→1), só depois K.
    # Regra genérica por tamanho do desenvolvimento (nunca por identidade do dataset): com ≥ ``large_dev_rows`` linhas usa-se no máximo ``m_large`` sementes.
    b_max_c: float = 80.0
    m_large: int = 3
    large_dev_rows: int = 1000

    def validate(self) -> None:
        self.selector.validate()
        if self.k_folds < 1:
            raise ValueError("k_folds >= 1")
        if self.b_max_rows < 1:
            raise ValueError("b_max_rows deve ser positivo")
        if self.coherence_metric not in ("usage_rate", "sc"):
            raise ValueError("coherence_metric deve ser 'usage_rate' ou 'sc'.")
        if self.m_seeds < 1 or self.m_large < 1 or self.b_max_c <= 0 or self.large_dev_rows < 1:
            raise ValueError("m_seeds, m_large >= 1; b_max_c > 0; large_dev_rows >= 1")


@dataclass
class LambdaStageResult:
    selection: SelectionResult
    accounting: Dict[str, Any]
    folds: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def chosen_params(self) -> Dict[str, Any]:
        return self.selection.chosen_params

    @property
    def status(self) -> str:
        return self.selection.status

    def to_dict(self) -> Dict[str, Any]:
        return {"selection": self.selection.to_dict(), "accounting": self.accounting, "folds": self.folds, "stage_version": STAGE_VERSION}


def stratified_folds(y: np.ndarray, k: int, seed: int) -> List[np.ndarray]:
    """K dobras estratificadas determinísticas (índices das linhas RETIDAS por dobra)."""
    rng = np.random.default_rng(int(seed))
    y = np.asarray(y)
    folds: List[List[int]] = [[] for _ in range(k)]
    offset = 0
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        rng.shuffle(members)
        for j, i in enumerate(members):
            folds[(offset + j) % k].append(int(i))
        offset += len(members)
    return [np.array(sorted(f), dtype=int) for f in folds]


def _nodes_of(model) -> int:
    n = getattr(model, "node_count_", None)
    return int(n) if n else 1


def _coherence_of(model) -> float:
    try:
        return float(model.semantic_audit_summary().get("ontology_usage_rate", 0.0))
    except Exception:
        return 0.0


def plan_k(requested: int, *, cost_first_fold_physical: int, b_max_rows: int) -> Tuple[int, str]:
    """Regra DETERMINÍSTICA e MEDIDA de redução de K (Manifest v2 §2): a 1.ª dobra é executada por completo (Original + todos os candidatos) e o seu custo
    FÍSICO medido é usado como estimativa de cada dobra seguinte (cache nova por dobra); K' = maior k ≤ K com ``k · custo_1.ª_dobra ≤ b_max``; mínimo 1."""
    cost = max(1, int(cost_first_fold_physical))
    for k in range(int(requested), 0, -1):
        if k * cost <= b_max_rows or k == 1:
            return k, ("k_requested" if k == requested else f"k_reduced_{requested}_to_{k}")
    return 1, "k_reduced_to_1"


def _make_oracle(oracle, oracle_factory, X_fit, y_fit, use_cache):
    o = oracle_factory(X_fit, y_fit) if oracle_factory is not None else oracle
    return CachedOracle(o) if use_cache else o


def run_lambda_stage(
    X_dev, y_dev, oracle, *,
    feature_names: Optional[Sequence[str]] = None,
    base_params: Optional[Mapping[str, Any]] = None,
    reloaded_params: Optional[Mapping[str, Any]] = None,
    reloaded_fit_kwargs: Optional[Mapping[str, Any]] = None,
    oracle_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    original_final_rows: Optional[int] = None,
    config: LambdaStageConfig = LambdaStageConfig(),
) -> LambdaStageResult:
    """Seleção cross-fit de (λ, calibração) só com dados de desenvolvimento. Devolve a decisão e a contabilidade completa."""
    from core.reloaded_v2_protocol import rows_of          # contabilidade lógica do modelo (import tardio: evita ciclo)
    from core.trepan_original import TrepanOriginalClassifier
    from core.trepan_reloaded_historical import TrepanReloadedClassifier

    config.validate()
    sc = config.selector
    X = np.asarray(X_dev, dtype=float)
    y = np.asarray(y_dev)
    base = dict(base_params or {})
    base.setdefault("random_state", sc.random_state)
    sem_kw = dict(reloaded_fit_kwargs or {})
    rparams = {k: v for k, v in dict(reloaded_params or {}).items() if k not in ("semantic_lambda", "semantic_calibration", "semantic_lambda_schedule", "semantic_lambda_gamma")}
    m_eff = int(config.m_seeds) if len(y) < int(config.large_dev_rows) else min(int(config.m_seeds), int(config.m_large))
    m_used, m_reason, b_eff = m_eff, "m_requested" if m_eff == int(config.m_seeds) else f"m_capped_{config.m_seeds}_to_{m_eff}_large_dev", int(config.b_max_rows)
    grid = [{"name": f"reloaded_l{float(l):g}" + (f"_{c}" if c else ""), "semantic_lambda": float(l), "semantic_calibration": c,
             "params": {"semantic_lambda": float(l), "semantic_calibration": c}} for l in sc.lambdas for c in sc.calibrations]
    for sched, lam0, gamma in sc.schedule_candidates:          # Fase 3c: λ por nó (calibração histórica)
        nm = f"reloaded_{'decay' if sched == 'depth_decay' else 'coverage'}_l{float(lam0):g}" + (f"_g{float(gamma):g}" if sched == "depth_decay" else "")
        grid.append({"name": nm, "semantic_lambda": float(lam0), "semantic_calibration": None, "semantic_lambda_schedule": sched,
                     "semantic_lambda_gamma": float(gamma),
                     "params": {"semantic_lambda": float(lam0), "semantic_calibration": None, "semantic_lambda_schedule": sched, "semantic_lambda_gamma": float(gamma)}})
    n_cand = len(grid)

    all_folds = stratified_folds(y, int(config.k_folds), sc.random_state)
    shared_cache = None
    if oracle_factory is None and config.use_cache:
        shared_cache = CachedOracle(oracle)               # mesmo oráculo em todas as dobras: uma só cache

    fold_records: List[Dict[str, Any]] = []
    pooled: Dict[str, List[Any]] = {"y": [], "yo": [], "orig": []}
    pooled_cand = {i: [] for i in range(n_cand)}
    nodes_orig: List[int] = []
    nodes_cand: Dict[int, List[int]] = {i: [] for i in range(n_cand)}
    coh_cand: Dict[int, List[float]] = {i: [] for i in range(n_cand)}
    physical_total = 0
    logical_total = 0
    probe_total = 0
    k_used, k_reason = int(config.k_folds), "k_requested"
    exhausted = False
    coherence_info: Optional[Dict[str, Any]] = None
    groups_given = sem_kw.get("semantic_feature_groups")
    sc_groups_ok = bool(groups_given is not None and any(g is not None for g in groups_given))
    coherence_effective = config.coherence_metric if (config.coherence_metric != "sc" or sc_groups_ok) else "usage_rate"
    q_fold_logical_original: Optional[int] = None
    f = 0
    while f < k_used:
        held = all_folds[f]
        fit_mask = np.ones(len(y), dtype=bool)
        fit_mask[held] = False
        Xf, yf, Xs, ys = X[fit_mask], y[fit_mask], X[held], y[held]
        cached = shared_cache if shared_cache is not None else _make_oracle(oracle, oracle_factory, Xf, yf, config.use_cache)
        before_phys = cached.stats["physical_rows"] if isinstance(cached, CachedOracle) else 0
        before_log = cached.stats["logical_rows"] if isinstance(cached, CachedOracle) else 0

        fold_models: list = []
        base_seed = int(base.get("random_state", sc.random_state))
        orig_preds, orig_nodes_f, q_orig_logical = [], [], 0
        cand_preds = {i: [] for i in range(n_cand)}
        nodes_f = {i: [] for i in range(n_cand)}
        coh_f = {i: [] for i in range(n_cand)}
        cand_logical = [0] * n_cand
        m_this = m_eff if f == 0 else m_used
        for j in range(m_this):                                    # m sementes de consultas por dobra (mesmos dados, cache partilhada)
            bj = dict(base, random_state=base_seed + j)
            orig = TrepanOriginalClassifier(**bj)
            orig.fit(Xf, oracle=cached, feature_names=feature_names)
            q_orig_logical += rows_of(orig)
            orig_preds.append(orig.predict(Xs)); orig_nodes_f.append(_nodes_of(orig))
            for i, g in enumerate(grid):
                m = TrepanReloadedClassifier(**bj, **rparams, **g["params"])
                m.fit(Xf, oracle=cached, feature_names=feature_names, **sem_kw)
                cand_logical[i] += rows_of(m)
                cand_preds[i].append(m.predict(Xs))
                nodes_f[i].append(_nodes_of(m))
                if config.coherence_metric == "sc" and sc_groups_ok:
                    fold_models.append((i, j, m))
                else:
                    coh_f[i].append(_coherence_of(m))
        if f == 0:
            q_fold_logical_original = q_orig_logical // m_this
        yo_s = np.asarray(cached.predict(Xs))
        if isinstance(cached, CachedOracle):
            d_phys_now = cached.stats["physical_rows"] - before_phys
        else:
            d_phys_now = q_orig_logical + sum(cand_logical)
        if f == 0:                                                 # plano (m, K) com o custo FÍSICO medido da 1.ª dobra completa e B_max efetivo
            q_ref = int(original_final_rows) if original_final_rows else (int(round(q_fold_logical_original * len(y) / max(1, len(y) - len(held)))) if q_fold_logical_original else None)
            b_eff = max(int(config.b_max_rows), int(round(float(config.b_max_c) * q_ref))) if q_ref else int(config.b_max_rows)
            per_seed = max(1, int(d_phys_now) // max(1, m_this))
            k_cfg = min(int(config.k_folds), len(all_folds))
            cand_m = sorted({m_eff, min(m_eff, 3), 1}, reverse=True)
            chosen = next((mm for mm in cand_m if k_cfg * per_seed * mm <= b_eff), None)
            if chosen is not None:
                m_used, k_used = chosen, k_cfg
                m_reason = m_reason if chosen == m_eff else f"m_reduced_{m_eff}_to_{chosen}_to_keep_K{k_cfg}"
                k_reason = "k_requested"
            else:
                m_used = 1
                k_used, k_reason = plan_k(int(config.k_folds), cost_first_fold_physical=per_seed, b_max_rows=b_eff)
                k_used = min(k_used, len(all_folds))
                m_reason = f"m_reduced_{m_eff}_to_1"
            # trunca a 1.ª dobra às primeiras m_used sementes (as restantes foram só medição de custo)
            orig_preds, orig_nodes_f = orig_preds[:m_used], orig_nodes_f[:m_used]
            for i in range(n_cand):
                cand_preds[i] = cand_preds[i][:m_used]
                nodes_f[i] = nodes_f[i][:m_used]
                coh_f[i] = coh_f[i][:m_used]
            fold_models = [t for t in fold_models if t[1] < m_used]
        for i in range(n_cand):
            nodes_cand[i].extend(nodes_f[i])
            coh_cand[i].extend(coh_f[i])
        if config.coherence_metric == "sc" and sc_groups_ok:
            from core.semantic_coherence import coherence_vector
            vec, coh_report = coherence_vector([m for _, _, m in fold_models], list(sem_kw["semantic_feature_groups"]), X, seed=int(sc.random_state))
            per_cand: dict = {}
            for (i, _, _), v in zip(fold_models, vec):
                per_cand.setdefault(i, []).append(float(v))
            for i, vals in per_cand.items():
                coh_cand[i].append(float(np.mean(vals)))
            coherence_info = coh_report
        for i in range(n_cand):
            pooled_cand[i].append(np.vstack(cand_preds[i]))        # [m_used, n_held]
        orig_pred = np.vstack(orig_preds)
        pooled["y"].append(ys); pooled["yo"].append(yo_s); pooled["orig"].append(orig_pred); nodes_orig.extend(orig_nodes_f)
        if isinstance(cached, CachedOracle):
            d_phys = cached.stats["physical_rows"] - before_phys
            d_log = cached.stats["logical_rows"] - before_log
            hits = cached.stats["hits"]
            cs = cached.summary()
        else:
            d_phys = d_log = q_orig_logical + sum(cand_logical)
            hits, cs = 0, {}
        physical_total += d_phys
        logical_total += d_log
        fold_records.append({"fold": f, "held_out_rows": int(len(held)), "fit_rows": int(len(yf)), "original_logical_rows": int(q_orig_logical),
                             "candidate_logical_rows": [int(c) for c in cand_logical], "physical_rows": int(d_phys), "logical_rows": int(d_log),
                             "cache": cs if shared_cache is None else None})
        f += 1
        if physical_total > b_eff and f < k_used:        # guarda dura entre dobras: só dobras COMPLETAS entram na decisão
            exhausted = True
            k_reason = f"budget_exhausted_after_{f}_folds"
            k_used = f
            break

    if shared_cache is not None:
        cs = shared_cache.summary()
        physical_total, logical_total, probe_total = cs["physical_rows"], cs["logical_rows"], cs["probe_rows"]
    else:
        probe_total = sum((r["cache"] or {}).get("probe_rows", 0) for r in fold_records)

    y_pool = np.concatenate(pooled["y"]); yo_pool = np.concatenate(pooled["yo"]); orig_pool = np.concatenate(pooled["orig"], axis=1)
    cands = []
    for i, g in enumerate(grid):
        cands.append({"name": g["name"], "semantic_lambda": g["semantic_lambda"], "semantic_calibration": g["semantic_calibration"],
                      "semantic_lambda_schedule": g.get("semantic_lambda_schedule"), "semantic_lambda_gamma": g.get("semantic_lambda_gamma"),
                      "pred": np.concatenate(pooled_cand[i], axis=1), "n_nodes": int(round(float(np.mean(nodes_cand[i])))), "coherence": float(np.mean(coh_cand[i]))})
    selection = select_from_predictions(
        y_true=y_pool, y_oracle=yo_pool, original_pred=orig_pool, candidates=cands, original_nodes=int(round(float(np.mean(nodes_orig)))),
        config=sc, selection_oracle_queries=int(physical_total), oracle_nested=oracle_factory is not None)

    q_o_ref = int(original_final_rows) if original_final_rows else None
    q_o_estimated = False
    if q_o_ref is None and q_fold_logical_original:
        q_o_ref, q_o_estimated = int(round(q_fold_logical_original * len(y) / max(1, len(y) - len(all_folds[0])))), True
    target = int(config.reference_multiplier * q_o_ref) if q_o_ref else None
    accounting = {
        "k_requested": int(config.k_folds), "k_used": int(k_used), "k_reason": k_reason, "budget_exhausted": bool(exhausted),
        "n_candidates": n_cand, "n_fits": int(k_used * (n_cand + 1) * int(m_used)), "pooled_selection_rows": int(len(y_pool)),
        "physical_rows": int(physical_total), "logical_rows": int(logical_total), "probe_rows": int(probe_total),
        "cache_hit_rate": (1.0 - physical_total / logical_total) if (config.use_cache and logical_total) else None,
        "rows_saved_by_cache": int(logical_total - physical_total) if config.use_cache else 0,
        "b_max_rows": int(config.b_max_rows), "b_max_effective": int(b_eff), "b_max_c": float(config.b_max_c), "within_b_max": bool(physical_total <= b_eff),
        "m_seeds_requested": int(config.m_seeds), "m_seeds_used": int(m_used), "m_reason": m_reason,
        "q_O_reference": q_o_ref, "q_O_reference_estimated": q_o_estimated, "target_28_qO": target,
        "physical_over_target": (physical_total / target) if target else None,
        "cache_enabled": bool(config.use_cache), "oracle_nested": oracle_factory is not None,
        "coherence_metric": config.coherence_metric, "coherence_metric_effective": coherence_effective,
        "coherence_fallback_reason": (None if coherence_effective == config.coherence_metric else "no_semantic_feature_groups"),
        "m_seeds": int(m_used),
        "coherence_report": coherence_info, "ontology_alignment_status": (coherence_info or {}).get("status"),
    }
    return LambdaStageResult(selection=selection, accounting=accounting, folds=fold_records)


__all__ = ["LambdaStageConfig", "LambdaStageResult", "run_lambda_stage", "plan_k", "stratified_folds", "STAGE_VERSION", "STATUS_INSUFFICIENT"]
