"""«Trepan-Reloaded (v4)» no produto (Fase 4.3): a base v4 decidida na 4.2 ao lado dos baselines, com opções desligadas por omissão.

``core/as_trepan.py`` (v3.4.3) e o executor (``core/benchmark/runner.py``) não se alteram: este módulo só acrescenta braços, como o executor da
campanha 4.2 (``base_v4`` ≡ ``g3a_l``: amostrador GMM + cortes oblíquos livres + folhas lineares v2).

ATRIBUIÇÃO. O nome é só um rótulo visual: a base v4 NÃO usa ontologia. A parte ontológica é apenas ``v4_owl − base_v4`` (opção 3b).
Uma partição e uma seed são exploratórias (``observed_only``). 5b e 6 são experimentos separados, fora da hierarquia.
"""
from __future__ import annotations

import contextlib
import dataclasses
import inspect
from typing import Any, Dict, List, Optional

import numpy as np

import core.as_trepan as AT
import core.benchmark.runner as RB
from core.as_trepan_v4 import AS4Options, v4_patched_trees, v4_tree_class
from core.v4.semantics import V4Semantics, semantics_from_owl

LABEL = "Trepan-Reloaded (v4)"
LABEL_OWL = "Trepan-Reloaded (v4) + OWL"
BASE_ARM, OWL_ARM = "base_v4", "v4_owl"
BASELINES = ("mlp_original", "c45", "trepan_original")
BASE_OPTIONS = AS4Options(sampler="gmm", oblique="free", sparse_leaf="v2")
OWL_OPTIONS = dataclasses.replace(BASE_OPTIONS, oblique="free+owl")
DEFAULT_ORACLE = AT.ORACLE_OPTIMIZED_ACC              # O2, o Oracle da campanha 4.2


@dataclasses.dataclass(frozen=True)
class ReloadedV4Options:
    """Extras do modo v4, todos desligados por omissão. Nenhum muda os baselines nem a base v4."""

    owl_oblique: bool = False              # 3b: braço ``v4_owl`` (cortes livres + cortes dentro do mesmo conceito-pai OWL)
    hybrid_teacher: bool = False           # 5b: experimento separado, com o seu próprio Oracle
    semantic_enrichment: bool = False      # 5c: diagnóstico no treino; não muda o Oracle
    anchored: bool = False                 # 6: AS-ancorado; experimento separado
    conformal: bool = False                # 7a: conjuntos de classes por folha
    conformal_alpha: float = 0.10

    def __post_init__(self):
        if not 0.0 < float(self.conformal_alpha) < 1.0:
            raise ValueError("conformal_alpha deve estar em ]0; 1[.")

    @property
    def needs_ontology(self) -> bool:
        return self.owl_oblique or self.hybrid_teacher or self.semantic_enrichment


@dataclasses.dataclass
class ExplanationContext:
    """O que 7a–7c precisam depois do treino: a partição de TREINO, o Oracle congelado e a estrutura OWL. Sem dados de teste."""

    X_train: np.ndarray
    oracle: Any
    semantics: V4Semantics
    y_train: Optional[np.ndarray] = None
    train_index: Optional[np.ndarray] = None


@contextlib.contextmanager
def capture_unit():
    """Guarda (só referências) o treino e o Oracle da execução, sem alterar nada. Serve também o modo v3.4.3, que não os devolve."""
    original, seen = RB.freeze_oracle, {}

    def spy(model, X, *a, **k):
        out = original(model, X, *a, **k)
        seen.setdefault("oracle", out)                       # o primeiro é o MLP original, o Oracle de todos os braços
        seen.setdefault("X_train", np.asarray(X, dtype=float))
        return out

    RB.freeze_oracle = spy
    try:
        yield seen
    finally:
        RB.freeze_oracle = original


def context_from_capture(seen: Dict[str, Any], semantics: Optional[V4Semantics] = None) -> Optional[ExplanationContext]:
    if "oracle" not in seen:
        return None
    return ExplanationContext(seen["X_train"], seen["oracle"], semantics or V4Semantics(reason="sem ontologia"))


@dataclasses.dataclass
class ReloadedV4Outcome(AT.ASTrepanOutcome):
    options: ReloadedV4Options = dataclasses.field(default_factory=ReloadedV4Options)
    context: Optional[ExplanationContext] = None
    conformal: Any = None                                      # LeafConformal ajustado (7a) ou None
    extras: Dict[str, Any] = dataclasses.field(default_factory=dict)      # resultados separados e diagnósticos, por opção


class _V4Runner(AT._CapturingRunner):
    """Os baselines correm exatamente como no v3.4.3; os braços v4 ligam os mecanismos por ``v4_patched_trees``."""

    def __init__(self, config, semantics: V4Semantics, owl_arm: bool):
        super().__init__(config)
        self._v4 = {BASE_ARM: (BASE_OPTIONS, None)}
        if owl_arm:
            self._v4[OWL_ARM] = (OWL_OPTIONS, semantics)
        base = self._specs["trepan_original"]
        for aid in self._v4:
            spec = dataclasses.replace(base, arm_id=aid, group="", role="v4_product", description=LABEL if aid == BASE_ARM else LABEL_OWL)
            self._specs[aid], self.v34_extra[aid] = spec, {}
            self.arms.append(spec)
        want = BASELINES + tuple(self._v4)
        self.arms = [a for a in self.arms if a.arm_id in want]
        self.unit: Dict[str, Any] = {}

    def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
        if params_from not in self._v4:
            return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
        with v4_patched_trees(*self._v4[params_from]):
            row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
        tree = AT._LAST_TREE[0]
        audit = tree.sparse_leaf_.audit_
        row.update(ll_node_count=audit["ll_node_count"], ll_linear_leaves=audit["ll_linear_leaves"], ll_linear_params=audit["ll_linear_params"])
        return row, pred

    def _run_arm(self, spec, *args, **kw):
        if not self.unit:
            v = inspect.signature(AT.V34Runner._run_arm).bind(self, spec, *args, **kw).arguments
            self.unit = {"X_train": np.asarray(v["Xtr"], dtype=float), "y_train": np.asarray(v["ytr"]), "X_test": np.asarray(v["Xte"], dtype=float),
                         "y_test": np.asarray(v["yte"]), "budget": dict(v["budget"]), "seed": int(v["seed"]), "oracle": v["fo"], "mlp": v["mlp_o"]}
        if spec.arm_id not in self._v4:
            return super()._run_arm(spec, *args, **kw)
        out = AT.V34Runner._run_arm(self, spec, *args, **kw)
        self.final_models[spec.arm_id] = AT._LAST_TREE[0]
        return out


def _guarded(fn) -> Dict[str, Any]:
    """Um extra que falhe fica registado com o motivo; nunca derruba o resultado principal."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return {"failed": f"{type(exc).__name__}: {exc}"}


def _hybrid(runner, sem, fit, seed) -> Dict[str, Any]:
    from core.trepan_original import TrepanOriginalClassifier
    from core.v4.hybrid_teacher import build_hybrid_teacher, separate_record
    u = runner.unit
    teacher, audit = build_hybrid_teacher(u["X_train"], u["y_train"], u["mlp"], sem, fit=fit, seed=seed)
    if teacher is None:
        return audit
    with teacher.scope("v4_hybrid_teacher"):
        tree = v4_tree_class(TrepanOriginalClassifier, BASE_OPTIONS)(**u["budget"], random_state=u["seed"]).fit(u["X_train"], oracle=teacher)
    return dict(audit, **separate_record(tree, teacher, u["X_test"], u["y_test"]))


def _enrichment(runner, owl_path, names) -> Dict[str, Any]:
    import pandas as pd
    from core.ontology_quality import OntologyQualityGate
    from core.ontology_reasoner import run_owl_reasoner
    from core.owl_runtime import load_ontology_isolated
    from core.semantic_enrichment import EnrichmentConfig, evaluate_semantic_enrichment
    onto = load_ontology_isolated(str(owl_path))
    reasoner = run_owl_reasoner(onto, engine="hermit", infer_property_values=True, debug=0)
    quality = OntologyQualityGate().evaluate(list(names), onto, reasoner_report=reasoner, require_reasoner=True)
    frame = pd.DataFrame(runner.unit["X_train"], columns=list(names))
    report = evaluate_semantic_enrichment(frame, runner.unit["y_train"], onto, quality_report=quality, reasoner_report=reasoner,
                                          config=EnrichmentConfig()).report
    return {"decision": report.get("decision"), "decision_reason": report.get("decision_reason"),
            "selected_semantic_features": report.get("selected_semantic_features"), "test_used": False, "oracle_changed": False}


def run_reloaded_v4(dataset, ontology_path: Optional[str] = None, *, seed: int = 42, oracle: str = DEFAULT_ORACLE,
                    options: ReloadedV4Options = ReloadedV4Options(), config=None, semantics: Optional[V4Semantics] = None,
                    encoding: Optional[Dict[str, Any]] = None) -> ReloadedV4Outcome:
    """Executa os baselines, a base v4 e os extras pedidos. ``semantics`` programática só para testes; na aplicação lê-se da OWL."""
    names = list(dataset.feature_names)
    if semantics is None:
        semantics = semantics_from_owl(str(ontology_path), names, origins=(encoding or {}).get("origins")) if ontology_path else \
            V4Semantics(reason="sem ontologia")
    extras: Dict[str, Any] = {}
    owl_arm = bool(options.owl_oblique and semantics.groups)
    if options.owl_oblique and not owl_arm:
        extras["owl_oblique"] = {"not_run": semantics.reason or "a ontologia não agrupa ≥ 2 atributos no mesmo conceito-pai"}
    cfg = config if config is not None else AT.as_trepan_config(seed)
    if oracle == AT.ORACLE_OPTIMIZED:
        cfg = dataclasses.replace(cfg, mlp_trials=AT.OPTIMIZED_MLP_TRIALS)
    runner = _V4Runner(cfg, semantics, owl_arm)
    conformal = None
    with AT.oracle_builder(oracle):
        result = runner.run(dataset, None)                    # a OWL só entra pelos mecanismos v4
        u = runner.unit
        if not u:
            raise RuntimeError(f"nenhum braço foi executado: {result.skipped}")
        fit = lambda X, y: RB.fit_mlp(X, y, u["seed"], cfg.mlp_trials, cfg.inner_cv_splits)[0]
        if options.conformal or options.anchored:
            from core.v4.calibration_unit import fit_calibration_unit
            try:
                unit = fit_calibration_unit(u["X_train"], u["y_train"], fit_mlp=fit, budget_for=runner._budget, options=BASE_OPTIONS, seed=u["seed"])
            except Exception as exc:  # noqa: BLE001
                unit, why = None, {"failed": f"unidade de calibração: {type(exc).__name__}: {exc}"}
                extras.update({k: why for k, on in (("conformal", options.conformal), ("anchored", options.anchored)) if on})
            tree = runner.final_models.get(BASE_ARM)
            if unit is not None and tree is not None and options.conformal:
                def conformal_step():
                    from core.v4.leaf_conformal import LeafConformal
                    c = LeafConformal(options.conformal_alpha).fit(unit, u["X_train"], u["y_train"], np.unique(dataset.y))
                    return {"object": c, **c.audit_, "test": c.describe(u["X_test"], u["y_test"], tree.predict(u["X_test"])),
                            "by_leaf": c.by_leaf(tree, u["X_train"])}
                extras["conformal"] = _guarded(conformal_step)
                conformal = extras["conformal"].pop("object", None)
            if unit is not None and tree is not None and options.anchored:
                def anchored_step():
                    from core.v4.anchored import AnchoredTree, anchored_record, select_beta0
                    sel = select_beta0(unit, u["X_train"], u["y_train"])
                    a = AnchoredTree(tree, u["X_train"], u["y_train"], sel["beta0"])
                    return dict(anchored_record(a, u["oracle"].predict(u["X_test"]), u["X_test"], u["y_test"]), selection=sel)
                extras["anchored"] = _guarded(anchored_step)
        if options.hybrid_teacher:
            extras["hybrid_teacher"] = _guarded(lambda: _hybrid(runner, semantics, fit, u["seed"]))
        if options.semantic_enrichment:
            extras["semantic_enrichment"] = _guarded(lambda: _enrichment(runner, ontology_path, names)) if ontology_path else {"not_run": "sem ontologia"}
    train = np.setdiff1d(np.arange(len(dataset.y)), result.predictions["test_row_index"].to_numpy()) if len(result.predictions) else None
    context = ExplanationContext(u["X_train"], u["oracle"], semantics, u["y_train"], train)
    return ReloadedV4Outcome(result=result, oracle=oracle, seed=int(seed), frame=result.frame(), models=dict(runner.final_models),
                             feature_names=names, encoding=encoding, options=options, context=context, conformal=conformal, extras=extras)


__all__ = ["ReloadedV4Options", "ReloadedV4Outcome", "ExplanationContext", "run_reloaded_v4", "capture_unit", "context_from_capture", "LABEL",
           "LABEL_OWL", "BASE_ARM", "OWL_ARM", "BASE_OPTIONS", "OWL_OPTIONS", "DEFAULT_ORACLE"]
