"""Seletor multiobjetivo do TREPAN Reloaded com porta de proteção estatística (Fase 2 do Reloaded evoluído).

Objetivo (OBJETIVO de seleção, nunca um resultado imposto; só dados de desenvolvimento, o teste nunca é aberto):

    Acc(R) ≥ Acc(Original),  Fid(R) ≥ Fid(Original)          (decisão INTERNA: só contra o Original equivalente, λ=0)
    Acc(R) ≥ Acc(C4.5),      Fid(R) ≥ Fid(C4.5)              (só REPORTE na avaliação EXTERNA final; nunca entra na decisão)

Mecanismo:
  1. Candidatos = Original (≡ Reloaded com λ=0, ponto seguro) + Reloaded com λ>0 (e calibrações opcionais), todos com o MESMO oráculo,
     dados de ajuste, semente e orçamento por árvore.
  2. Avaliação numa partição de SELEÇÃO interna (disjunta do ajuste): acurácia face aos rótulos reais, fidelidade face ao oráculo,
     complexidade (nós) e coerência semântica (proxy: taxa de uso da ontologia nos splits).
  3. Porta de proteção: um candidato semântico só é elegível se o limite inferior (bootstrap emparelhado, unilateral, nível ``alpha``) da
     diferença de cada métrica face ao ORIGINAL EQUIVALENTE (λ=0) for ≥ −δ. O C4.5 NÃO participa na seleção/rejeição: usar um concorrente
     na regra de decisão faria do Reloaded um meta-seletor dependente do concorrente e rejeitaria melhorias legítimas da ontologia sempre que
     o oráculo fosse inferior ao C4.5. O C4.5 e o Original entram apenas em ``evaluate_external`` (teste independente, só para reporte).
  4. Frente de Pareto entre elegíveis; escolha por maximin da margem (pior condição), depois menos nós, depois λ menor.
  5. Se nenhum candidato semântico for elegível, devolve o Original equivalente (λ=0) com estado ``MIRRORED_ORIGINAL`` — NUNCA declarado como
     sucesso; se a seleção for pequena demais, ``INSUFFICIENT_EVIDENCE``.

Honestidade metodológica: isto controla a não-inferioridade na validação interna com uma taxa de erro declarada; NÃO garante «≥» no teste
(maldição do vencedor). Todas as consultas ao oráculo da seleção são contabilizadas (``selection_oracle_queries``).
Dataset-agnóstico: não conhece nomes de datasets nem formas fixas.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SELECTOR_VERSION = "1.0"

CONDITIONS = ("accuracy_vs_original", "fidelity_vs_original")                      # decisão interna: SÓ contra o Original equivalente (λ=0)
EXTERNAL_CONDITIONS = ("accuracy_vs_original", "accuracy_vs_c45", "fidelity_vs_original", "fidelity_vs_c45")   # reporte externo (nunca decide)

STATUS_SELECTED = "SELECTED_SEMANTIC"
STATUS_MIRRORED = "MIRRORED_ORIGINAL"
STATUS_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class SelectorConfig:
    lambdas: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    calibrations: Tuple[Optional[str], ...] = (None, "bounded")
    # Fase 3c: candidatos λ por nó (schedule, λ₀, γ); por omissão nenhum (comportamento da Fase 2/3a/3b inalterado)
    schedule_candidates: Tuple[Tuple[str, float, float], ...] = ()
    delta: float = 0.0                 # margem de não-inferioridade (fração; 0.01 = 1 ponto percentual)
    alpha: float = 0.10                # nível unilateral do limite inferior bootstrap
    n_bootstrap: int = 1000
    selection_fraction: float = 0.30
    min_selection_rows: int = 30       # abaixo disto não há evidência: espelha o Original
    # Independência do oráculo: se ele coincidir com os rótulos reais em mais desta fração das linhas de seleção, é quase certo que as viu no treino
    # (acurácia ≈ fidelidade por construção) e a seleção NÃO é independente; recusa-se selecionar (use ``oracle_factory``/oráculo OOF).
    max_oracle_label_agreement: float = 0.97
    random_state: int = 42

    def validate(self) -> None:
        if not self.lambdas or any(not (0.0 < float(l) <= 1.0) for l in self.lambdas):
            raise ValueError("lambdas deve conter valores em (0, 1] (λ=0 é o Original, sempre presente).")
        for sched, lam0, gamma in self.schedule_candidates:
            if sched not in ("depth_decay", "coverage") or not (0.0 < float(lam0) <= 1.0) or not (0.0 < float(gamma) <= 1.0):
                raise ValueError("schedule_candidates: (schedule em {'depth_decay','coverage'}, λ₀ em (0,1], γ em (0,1]).")
        if not (0.0 < self.alpha < 0.5):
            raise ValueError("alpha deve estar em (0, 0.5).")
        if self.n_bootstrap < 100:
            raise ValueError("n_bootstrap deve ser >= 100.")
        if not (0.05 <= self.selection_fraction <= 0.5):
            raise ValueError("selection_fraction deve estar em [0.05, 0.5].")
        if self.delta < 0:
            raise ValueError("delta deve ser >= 0.")
        if not (0.5 < self.max_oracle_label_agreement <= 1.0):
            raise ValueError("max_oracle_label_agreement deve estar em (0.5, 1].")

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class CandidateRow:
    name: str
    semantic_lambda: float
    semantic_calibration: Optional[str]
    accuracy: float
    fidelity: float
    n_nodes: int
    coherence: float
    lower_bounds: Dict[str, Optional[float]] = field(default_factory=dict)   # condição → limite inferior da diferença
    failed_conditions: List[str] = field(default_factory=list)
    eligible: bool = False
    margin: Optional[float] = None                                           # min dos limites inferiores (maximin)
    identical_to_original: bool = False                                      # previsões idênticas às do Original na seleção (sem efeito real)
    strict_conditions: List[str] = field(default_factory=list)               # condições com limite inferior > 0 (ganho estrito, não só não-inferioridade)
    semantic_lambda_schedule: Optional[str] = None                           # Fase 3c
    semantic_lambda_gamma: Optional[float] = None


@dataclass
class SelectionResult:
    status: str
    chosen: str
    chosen_params: Dict[str, Any]
    rows: List[CandidateRow]
    reference_original: Dict[str, float]
    n_selection_rows: int
    pareto_front: List[str]
    reasons: List[str]
    config_fingerprint: str
    selector_version: str = SELECTOR_VERSION
    selection_oracle_queries: int = 0
    oracle_label_agreement_selection: Optional[float] = None    # acordo oráculo×rótulos reais na seleção (diagnóstico de independência)
    oracle_nested: bool = False                                   # oráculo treinado só na partição de ajuste (independente da seleção)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------------------------------------------------------
# Camada estatística pura (sem treino): testável com previsões sintéticas.
# ---------------------------------------------------------------------------------------------------------------------------
def per_instance_vectors(y_true: Sequence, y_oracle: Sequence, pred: Sequence) -> Dict[str, np.ndarray]:
    """Vetores 0/1 por instância: acerto face ao rótulo real e acordo com o oráculo."""
    y_true, y_oracle, pred = np.asarray(y_true), np.asarray(y_oracle), np.asarray(pred)
    if pred.ndim == 2:        # Fase 3e/3f: m sementes de consultas [m, n]; o vetor por instância é a fração de sementes certas/concordantes (média das m)
        return {"correct": (pred == y_true[None, :]).astype(float).mean(axis=0), "agree": (pred == y_oracle[None, :]).astype(float).mean(axis=0)}
    return {"correct": (pred == y_true).astype(float), "agree": (pred == y_oracle).astype(float)}


def bootstrap_lower_bound(diff: np.ndarray, *, alpha: float, n_bootstrap: int, seed: int) -> float:
    """Limite inferior unilateral (percentil ``alpha``) da média da diferença emparelhada. Determinístico dada a semente."""
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    if n == 0:
        return float("-inf")
    if np.all(diff == diff[0]):
        return float(diff[0])                  # diferença constante: sem incerteza
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 100.0 * float(alpha)))


def _condition_diff(cand: Mapping[str, np.ndarray], ref: Mapping[str, np.ndarray], condition: str) -> np.ndarray:
    key = "correct" if condition.startswith("accuracy") else "agree"
    return cand[key] - ref[key]


def _seed_for(config: SelectorConfig, cand_index: int, cond_index: int) -> int:
    return int(config.random_state) * 100003 + cand_index * 101 + cond_index


def pareto_front_indices(rows: Sequence[CandidateRow]) -> List[int]:
    """Índices não dominados em (acurácia↑, fidelidade↑, nós↓, coerência↑)."""
    def key(r: CandidateRow):
        return (r.accuracy, r.fidelity, -float(r.n_nodes), r.coherence)

    out = []
    for i, r in enumerate(rows):
        ki = key(r)
        dominated = any(
            j != i and all(a >= b - 1e-12 for a, b in zip(key(o), ki)) and any(a > b + 1e-12 for a, b in zip(key(o), ki))
            for j, o in enumerate(rows)
        )
        if not dominated:
            out.append(i)
    return out


def _chosen_params(row: "CandidateRow") -> Dict[str, Any]:
    out: Dict[str, Any] = {"semantic_lambda": row.semantic_lambda, "semantic_calibration": row.semantic_calibration}
    if row.semantic_lambda_schedule is not None:           # só presente nas famílias da Fase 3c (as outras mantêm o contrato anterior)
        out["semantic_lambda_schedule"] = row.semantic_lambda_schedule
        out["semantic_lambda_gamma"] = float(row.semantic_lambda_gamma if row.semantic_lambda_gamma is not None else 0.7)
    return out


def select_from_predictions(
    *,
    y_true: Sequence,
    y_oracle: Sequence,
    original_pred: Sequence,
    candidates: Sequence[Mapping[str, Any]],
    original_nodes: int = 1,
    config: SelectorConfig = SelectorConfig(),
    selection_oracle_queries: int = 0,
    oracle_nested: bool = False,
) -> SelectionResult:
    """Decide o candidato a partir de previsões na partição de seleção.

    ``candidates``: mapeamentos com ``name``, ``semantic_lambda``, ``semantic_calibration``, ``pred``, ``n_nodes``, ``coherence``.
    A decisão depende só de ``y_true``, ``y_oracle``, ``original_pred`` e dos candidatos: NÃO há parâmetro do C4.5 (por desenho).
    """
    config.validate()
    y_true, y_oracle, original_pred = np.asarray(y_true), np.asarray(y_oracle), np.asarray(original_pred)
    n = len(y_true)
    orig_vec = per_instance_vectors(y_true, y_oracle, original_pred)
    ref_o = {"accuracy": float(orig_vec["correct"].mean()), "fidelity": float(orig_vec["agree"].mean())} if n else {"accuracy": 0.0, "fidelity": 0.0}
    agreement = float(np.mean(y_oracle == y_true)) if n else 0.0

    rows: List[CandidateRow] = [CandidateRow(
        name="original", semantic_lambda=0.0, semantic_calibration=None, accuracy=ref_o["accuracy"], fidelity=ref_o["fidelity"],
        n_nodes=int(original_nodes), coherence=0.0, eligible=True)]
    reasons: List[str] = []

    contaminated = bool(n and agreement > config.max_oracle_label_agreement and not oracle_nested)
    if n < config.min_selection_rows or contaminated:
        if contaminated:
            reasons.append(f"o oráculo coincide com os rótulos reais em {agreement:.1%} das linhas de seleção (> {config.max_oracle_label_agreement:.0%}): "
                           "provável que as tenha visto no treino (acurácia ≈ fidelidade por construção); a seleção não é independente; "
                           "use um oráculo aninhado/OOF (oracle_factory); devolve o Original equivalente")
        else:
            reasons.append(f"seleção com {n} linhas < {config.min_selection_rows}: sem evidência suficiente; devolve o Original equivalente")
        return SelectionResult(
            status=STATUS_INSUFFICIENT, chosen="original", chosen_params={"semantic_lambda": 0.0, "semantic_calibration": None},
            rows=rows, reference_original=ref_o, n_selection_rows=n,
            pareto_front=["original"], reasons=reasons, config_fingerprint=config.fingerprint(),
            selection_oracle_queries=int(selection_oracle_queries), oracle_label_agreement_selection=agreement, oracle_nested=bool(oracle_nested))

    for k, cand in enumerate(candidates, start=1):
        vec = per_instance_vectors(y_true, y_oracle, cand["pred"])
        row = CandidateRow(
            name=str(cand["name"]), semantic_lambda=float(cand["semantic_lambda"]), semantic_calibration=cand.get("semantic_calibration"),
            accuracy=float(vec["correct"].mean()), fidelity=float(vec["agree"].mean()), n_nodes=int(cand.get("n_nodes", 1)),
            coherence=float(cand.get("coherence", 0.0)), semantic_lambda_schedule=cand.get("semantic_lambda_schedule"),
            semantic_lambda_gamma=cand.get("semantic_lambda_gamma"))
        for ci, cond in enumerate(CONDITIONS):
            lb = bootstrap_lower_bound(_condition_diff(vec, orig_vec, cond), alpha=config.alpha, n_bootstrap=config.n_bootstrap, seed=_seed_for(config, k, ci))
            row.lower_bounds[cond] = lb
            if lb < -float(config.delta) - 1e-12:
                row.failed_conditions.append(cond)
        row.margin = min(row.lower_bounds.values()) if row.lower_bounds else None
        row.eligible = not row.failed_conditions
        row.strict_conditions = [c for c, v in row.lower_bounds.items() if v is not None and v > 1e-12]
        row.identical_to_original = bool(np.array_equal(np.asarray(cand["pred"]), original_pred))
        rows.append(row)

    # Um candidato com previsões idênticas às do Original é «espelho»: elegível, mas não conta como seleção semântica.
    eligible_sem = [r for r in rows[1:] if r.eligible and not r.identical_to_original]
    front = pareto_front_indices([rows[0]] + eligible_sem)
    front_names = [([rows[0]] + eligible_sem)[i].name for i in front]

    if not eligible_sem:
        reasons.append("nenhum candidato semântico com efeito próprio passou a porta de proteção; devolve o Original equivalente (λ=0), sem declarar ganho")
        failures = {r.name: r.failed_conditions for r in rows[1:]}
        reasons.append(f"condições falhadas por candidato: {failures}")
        chosen_row, status = rows[0], STATUS_MIRRORED
    else:
        pool = [r for r in eligible_sem if r.name in front_names] or eligible_sem
        pool.sort(key=lambda r: (-(r.margin if r.margin is not None else float("-inf")), r.n_nodes, r.semantic_lambda, r.name))
        chosen_row, status = pool[0], STATUS_SELECTED
        reasons.append(f"candidato {chosen_row.name} elegível; maximin da margem = {chosen_row.margin:+.4f}; nós = {chosen_row.n_nodes}; "
                       f"ganho estrito (limite inferior > 0) em: {chosen_row.strict_conditions or 'nenhuma condição (só não-inferioridade)'}")
    return SelectionResult(
        status=status, chosen=chosen_row.name,
        chosen_params=_chosen_params(chosen_row),
        rows=rows, reference_original=ref_o, n_selection_rows=n,
        pareto_front=front_names, reasons=reasons, config_fingerprint=config.fingerprint(),
        selection_oracle_queries=int(selection_oracle_queries), oracle_label_agreement_selection=agreement, oracle_nested=bool(oracle_nested))


# ---------------------------------------------------------------------------------------------------------------------------
# Envoltório: treina os candidatos na partição de ajuste e seleciona na partição de seleção.
# ---------------------------------------------------------------------------------------------------------------------------
def _stratified_split(y: np.ndarray, fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    idx = np.arange(len(y))
    sel: List[int] = []
    for c in np.unique(y):
        members = idx[y == c]
        rng.shuffle(members)
        k = int(round(len(members) * fraction))
        if len(members) >= 2:
            k = min(max(k, 1), len(members) - 1)
        sel.extend(members[:k].tolist())
    sel_arr = np.array(sorted(sel), dtype=int)
    fit_arr = np.setdiff1d(idx, sel_arr)
    return fit_arr, sel_arr


def _coherence_of(model) -> float:
    try:
        return float(model.semantic_audit_summary().get("ontology_usage_rate", 0.0))
    except Exception:       # modelos sem auditoria semântica
        return 0.0


def _nodes_of(model) -> int:
    n = getattr(model, "node_count_", None)
    return int(n) if n else 1


def select_reloaded_config(
    X_dev,
    y_dev,
    oracle,
    *,
    feature_names: Optional[Sequence[str]] = None,
    base_params: Optional[Mapping[str, Any]] = None,
    reloaded_fit_kwargs: Optional[Mapping[str, Any]] = None,
    reloaded_params: Optional[Mapping[str, Any]] = None,
    oracle_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    config: SelectorConfig = SelectorConfig(),
) -> SelectionResult:
    """Treina Original e os candidatos Reloaded na partição de ajuste e seleciona na de seleção (só dados de desenvolvimento).
    O C4.5 não é treinado nem consultado aqui: só entra em ``evaluate_external``.

    ``oracle_factory(X_fit, y_fit)``: devolve um oráculo treinado SÓ na partição de ajuste (mesmos hiperparâmetros do oráculo final); é usado para ajustar
    Original/candidatos e para rotular a seleção, tornando-a independente do treino do oráculo. Sem ele, ``oracle`` tem de não ter visto as linhas de seleção
    (a salvaguarda ``max_oracle_label_agreement`` recusa selecionar quando isso é provável).
    ``reloaded_params``: parâmetros semânticos adicionais do construtor do Reloaded (α, β, EFSR, ...), comuns a todos os candidatos; ``semantic_lambda`` e
    ``semantic_calibration`` são sempre os do candidato. ``X_dev``/``y_dev``: desenvolvimento (NUNCA o teste). ``oracle``: o mesmo oráculo congelado para todos. ``base_params``: parâmetros comuns
    (orçamento, profundidade, ...). ``reloaded_fit_kwargs``: entradas semânticas do ``fit`` do Reloaded (profundidades, pesos, projetor, ...).
    """
    from core.trepan_original import TrepanOriginalClassifier
    from core.trepan_reloaded_historical import TrepanReloadedClassifier

    config.validate()
    X = np.asarray(X_dev, dtype=float)
    y = np.asarray(y_dev)
    base = dict(base_params or {})
    base.setdefault("random_state", config.random_state)
    sem_kw = dict(reloaded_fit_kwargs or {})
    rparams = {k: v for k, v in dict(reloaded_params or {}).items() if k not in ("semantic_lambda", "semantic_calibration", "semantic_lambda_schedule", "semantic_lambda_gamma")}
    fit_idx, sel_idx = _stratified_split(y, config.selection_fraction, config.random_state)
    Xf, Xs, yf, ys = X[fit_idx], X[sel_idx], y[fit_idx], y[sel_idx]
    if oracle_factory is not None:
        oracle = oracle_factory(Xf, yf)
    y_oracle_sel = np.asarray(oracle.predict(Xs))

    queries = 0
    original = TrepanOriginalClassifier(**base)
    original.fit(Xf, oracle=oracle, feature_names=feature_names)
    queries += int(getattr(original, "oracle_query_count_", 0) or 0)
    orig_pred = original.predict(Xs)

    cands: List[Dict[str, Any]] = []
    for lam in config.lambdas:
        for cal in config.calibrations:
            name = f"reloaded_l{lam:g}" + (f"_{cal}" if cal else "")
            m = TrepanReloadedClassifier(**base, **rparams, semantic_lambda=float(lam), semantic_calibration=cal)
            m.fit(Xf, oracle=oracle, feature_names=feature_names, **sem_kw)
            queries += int(getattr(m, "oracle_query_count_", 0) or 0)
            cands.append({"name": name, "semantic_lambda": float(lam), "semantic_calibration": cal, "pred": m.predict(Xs),
                          "n_nodes": _nodes_of(m), "coherence": _coherence_of(m)})
    return select_from_predictions(
        y_true=ys, y_oracle=y_oracle_sel, original_pred=orig_pred, candidates=cands,
        original_nodes=_nodes_of(original), config=config, selection_oracle_queries=queries,
        oracle_nested=oracle_factory is not None)


# ---------------------------------------------------------------------------------------------------------------------------
# Avaliação EXTERNA independente (conjunto de teste; SÓ reporte — nunca decide nem retroalimenta a seleção).
# ---------------------------------------------------------------------------------------------------------------------------
def evaluate_external(
    *,
    y_true: Sequence,
    y_oracle: Sequence,
    original_pred: Sequence,
    reloaded_pred: Sequence,
    c45_pred: Optional[Sequence] = None,
    selection: Optional[SelectionResult] = None,
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Relata Acc/Fid de Original, Reloaded e C4.5 no teste e as 4 condições «≥» com limites bootstrap emparelhados.

    Cada condição devolve ``diff`` (estimativa pontual), ``lower``/``upper`` (limites unilaterais ``alpha`` e ``1-alpha``), ``satisfied`` (diff ≥ 0) e
    ``strict`` (lower > 0). ``mirrored`` indica que o Reloaded escolhido foi o Original equivalente. Uma condição não satisfeita NÃO é corrigida nem
    escondida: é o resultado (p.ex. ``HIERARCHY_INFEASIBLE`` quando o próprio Original não supera o C4.5).
    """
    y_true, y_oracle = np.asarray(y_true), np.asarray(y_oracle)
    vecs = {"original": per_instance_vectors(y_true, y_oracle, original_pred), "reloaded": per_instance_vectors(y_true, y_oracle, reloaded_pred)}
    if c45_pred is not None:
        vecs["c45"] = per_instance_vectors(y_true, y_oracle, c45_pred)
    out: Dict[str, Any] = {"models": {k: {"accuracy": float(v["correct"].mean()), "fidelity": float(v["agree"].mean())} for k, v in vecs.items()},
                           "conditions": {}, "n_test": int(len(y_true)), "used_for_selection": False}
    for ci, cond in enumerate(EXTERNAL_CONDITIONS):
        ref = "c45" if cond.endswith("_c45") else "original"
        if ref not in vecs:
            out["conditions"][cond] = None
            continue
        key = "correct" if cond.startswith("accuracy") else "agree"
        d = vecs["reloaded"][key] - vecs[ref][key]
        lo = bootstrap_lower_bound(d, alpha=alpha, n_bootstrap=n_bootstrap, seed=random_state * 7919 + ci)
        hi = -bootstrap_lower_bound(-d, alpha=alpha, n_bootstrap=n_bootstrap, seed=random_state * 7919 + 50 + ci)
        diff = float(d.mean())
        out["conditions"][cond] = {"diff": diff, "lower": lo, "upper": hi, "satisfied": bool(diff >= 0.0), "strict": bool(lo > 1e-12)}
    if selection is not None:
        out["selection_status"] = selection.status
        out["mirrored"] = bool(selection.status != STATUS_SELECTED)
    return out


__all__ = [
    "SelectorConfig", "SelectionResult", "CandidateRow", "select_from_predictions", "select_reloaded_config", "evaluate_external", "bootstrap_lower_bound",
    "EXTERNAL_CONDITIONS",
    "per_instance_vectors", "pareto_front_indices", "SELECTOR_VERSION", "CONDITIONS",
    "STATUS_SELECTED", "STATUS_MIRRORED", "STATUS_INSUFFICIENT",
]
