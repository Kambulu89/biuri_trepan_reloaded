"""BenchmarkRunner genérico: o MESMO protocolo para qualquer dataset (com ou sem ontologia)."""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from core.benchmark import manifest as mf
from core.benchmark.metrics import OracleInfo, evaluate_model, minority_class
from core.benchmark.semantic import (
    NoSemanticProvider, OwlSemanticProvider, SemanticContext, ShuffledSemanticProvider,
)
from core.benchmark.splits import SplitSpec, assert_disjoint, inner_folds, make_splits
from core.benchmark.ontology_gate import ontology_category, ontology_gate_fields
from core.benchmark.preprocessing import preprocessing_record
from core.benchmark.timing import ARM_TIME_KEY, StageTimer
from core import trepan_scientific_tuning as _tuning_module
from core.benchmark.preprocessing import preprocessing_record
from core.benchmark.structure import c45_structure, structure_columns, trepan_structure
from core.c45_j48_tree import C45Classifier
from core.controlled_trepan_experiment import ControlledTrepanConfig
from core.trepan_scientific_tuning import ScientificTrepanSearchConfig, tune_scientific_trepan
from core.controlled_trepan_experiment import OriginalOracleProjection
from core.evaluation_protocol import EvaluationProtocolGuard, PartitionRole
from core.mlp_factory import build_mlp_for_data
from core.scientific_experiment_contract import OracleContractViolation, freeze_oracle
from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from core.tree_build_report import c45_complexity, trepan_complexity

ORACLE_ORIGINAL = "MLP Original"
ORACLE_ONTOLOGICAL = "MLP Ontológico"


@dataclass(frozen=True)
class TreeBudget:
    """Orçamento IDÊNTICO para todos os braços TREPAN (fairness). ``None`` = regra automática declarada."""
    min_sample: Optional[int] = None          # auto: max(n_train, min(1000, max(120, 3*n_train)))
    max_queries: Optional[int] = None         # auto: max_nodes * min_sample (cada nó pode receber a sua amostra)
    max_nodes: int = 31
    max_depth: int = 8
    max_n: int = 3
    beam_width: int = 2
    min_samples_leaf: int = 2
    max_features_per_node: int = 12


@dataclass(frozen=True)
class BenchmarkConfig:
    seeds: Sequence[int] = (11, 22, 33, 44, 55, 66, 77, 88, 99, 111)   # fixadas ANTES dos resultados
    scheme: str = "holdout"                    # holdout | repeated_cv
    test_size: float = 0.25
    n_splits: int = 5
    n_repeats: int = 2
    base_seed: int = 42
    tree: TreeBudget = TreeBudget()
    mlp_trials: int = 0                        # MESMO nº de trials para MLP Original e Ontológico
    oracle_gate_margin: float = 0.01           # MLP Ontológico só é oráculo se ganhar > margin no CV INTERNO
    inner_cv_splits: int = 3
    alpha: float = 0.35                        # peso OntoDepth do Gain_Reloaded
    beta: float = 0.20                         # peso ErrorCoverage
    semantic_lambdas: Sequence[float] = (1.0,) # λ multiplica (alpha, beta); sensibilidade: p.ex. (0.5, 1.0, 2.5)
    extra_ablations: bool = True
    save_predictions: bool = True
    n_boot: int = 10000
    ci_alpha: float = 0.05
    reasoner_engine: str = "hermit"
    onto_weight: float = 1.35
    # Protocolo estrutural comum (congelado): a configuração estrutural (purity_epsilon, max_nodes, orçamento) é escolhida só no
    # treino, pelo tuning científico, usando APENAS o TREPAN Original e o FrozenOracle -> ontology-blind. A MESMA configuração é
    # aplicada a C, D, E e F. ``structure_tuning=False`` usa o TreeBudget fixo (só para testes rápidos).
    structure_tuning: bool = True
    structure_search: Optional[ScientificTrepanSearchConfig] = None      # None -> CV 5x3 científica
    # False: não treina o MLP ontológico nem corre o gate/braços de OUTRO oráculo (fora de A–F): só o benchmark principal.
    different_oracle_experiment: bool = True
    # B1 (EXPERIMENTAL; vazio por omissão => lista de braços e configuração IDÊNTICAS às anteriores): variantes de calibração do contributo
    # semântico avaliadas como braços adicionais (E-like) + controlo permutado, com o mesmo MLP, oráculo, ontologia e tuning estrutural.
    b1_calibrations: Sequence[str] = ()                 # subconjunto de ("tiebreak", "bounded", "calibrated")
    b1_lambdas: Sequence[float] = ()                    # grelha de lambda_cap (bounded/calibrated); tiebreak não usa λ
    # B2-C (EXPERIMENTAL, piloto DEV; False por omissão => lista de braços e configuração IDÊNTICAS às anteriores): fallback estatístico local
    # + corrente RNG semântica separada (Doc. 20), em 4 configurações B1 (histórico, tiebreak, calibrado λ=0,2 e 0,4) + Original na representação OWL.
    b2c_pilot: bool = False
    # Amostragem coerente (EXPERIMENTAL; False por omissão ⇒ lista de braços e configuração IDÊNTICAS às anteriores; Doc. 22).
    coherent_pilot: bool = False
    # Controlos parciais da ontologia permutada (P2, Doc. 23): contextos extra «structure» e «features». False por omissão ⇒ nada muda.
    causal_pilot: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["semantic_lambdas"] = list(self.semantic_lambdas)
        if not self.b2c_pilot:
            d.pop("b2c_pilot", None)
        if not self.coherent_pilot:
            d.pop("coherent_pilot", None)
        if not self.causal_pilot:
            d.pop("causal_pilot", None)
        if not self.b1_calibrations:                    # config sem B1 serializa exatamente como antes
            d.pop("b1_calibrations", None)
            d.pop("b1_lambdas", None)
        else:
            d["b1_calibrations"] = list(self.b1_calibrations)
            d["b1_lambdas"] = list(self.b1_lambdas)
        return d


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    class_labels: Optional[List[Any]] = None   # ordem das classes (ex.: ordem do ARFF); preservada nas métricas

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=float)
        self.y = np.asarray(self.y)
        self.feature_names = [str(f) for f in self.feature_names]
        if self.X.ndim != 2 or self.X.shape[1] != len(self.feature_names) or len(self.y) != len(self.X):
            raise ValueError("Dataset inconsistente (X, y, feature_names).")
        if not np.isfinite(self.X).all():
            raise ValueError("X contém NaN/Inf: faça a imputação antes do benchmark.")
        if self.class_labels is None:
            self.class_labels = list(np.unique(self.y))

    @classmethod
    def from_frame(cls, name: str, frame: pd.DataFrame, target: Optional[str] = None) -> "Dataset":
        target = target or frame.columns[-1]
        feats = [c for c in frame.columns if c != target]
        X = frame[feats].apply(pd.to_numeric, errors="raise").to_numpy(float)
        codes, uniques = pd.factorize(frame[target])
        return cls(name, X, codes, [str(c) for c in feats], list(range(len(uniques))))

    @classmethod
    def from_csv(cls, path: str, target: Optional[str] = None, name: Optional[str] = None) -> "Dataset":
        return cls.from_frame(name or Path(path).stem, pd.read_csv(path), target)

    @classmethod
    def from_file(cls, path: str, target: Optional[str] = None, name: Optional[str] = None) -> "Dataset":
        """CSV/TSV/ARFF genérico (features numéricas). Em ARFF a ORDEM DAS CLASSES declarada é preservada."""
        p = Path(path)
        if p.suffix.lower() != ".arff":
            return cls.from_csv(path, target, name)
        from core.arff_schema import parse_arff_class_order
        from core.data_loading import load_tabular
        from core.scientific_errors import DataContractError
        frame, _ = load_tabular(p)
        target = target or str(frame.columns[-1])
        schema = frame.attrs.get("arff_schema") or {}
        nominal = [c for c in frame.columns if c != target and (schema.get(str(c)) or {}).get("type") == "nominal"]
        if nominal:   # o benchmark é exclusivamente numérico: converter um nominal (ex.: {01,1}) fundiria categorias em silêncio
            raise DataContractError(
                "O benchmark aceita apenas atributos numéricos; atributo(s) nominal(is) declarado(s) no ARFF: "
                + ", ".join(map(str, nominal)) + ". Use o pipeline de produção, que preserva as categorias declaradas.")
        order = [str(c) for c in parse_arff_class_order(p, target)]
        y_raw = frame[target].map(lambda v: v.decode() if isinstance(v, bytes) else str(v))
        missing = y_raw.isin(["?", "", "nan", "None"]) | frame[target].isna()
        if missing.any():
            raise DataContractError(
                f"O benchmark não aceita alvo ausente: {int(missing.sum())} linha(s) com '?' na coluna {target!r}. "
                "Remova-as explicitamente antes do benchmark (o '?' nunca é tratado como classe).")
        if order and set(y_raw.unique()) <= set(order):
            codes = y_raw.map({c: i for i, c in enumerate(order)}).to_numpy()
            labels = list(range(len(order)))
        else:
            codes, uniques = pd.factorize(y_raw)
            labels = list(range(len(uniques)))
        feats = [c for c in frame.columns if c != target]
        X = frame[feats].apply(pd.to_numeric, errors="raise").to_numpy(float)
        return cls(name or p.stem, X, codes, [str(c) for c in feats], labels)


@dataclass
class ArmSpec:
    arm_id: str
    family: str                  # mlp | c45 | trepan_original | trepan_reloaded
    description: str
    tree_space: str = "orig"     # orig | enr
    oracle: Optional[str] = None  # mlp_original | mlp_ontological | selected
    semantic: str = "none"       # none | real | shuffled
    lam: float = 0.0
    max_n: Optional[int] = None
    active_queries: bool = True
    error_focus: bool = True
    needs_semantic: bool = False
    role: str = "main"           # main | ablation | sensitivity | different_oracle_experiment
    group: str = ""              # A..F no benchmark principal
    control: bool = False        # controlo negativo (nunca é evidência de uso da ontologia)
    calibration: Optional[str] = None    # B1: tiebreak | bounded | calibrated (None = score histórico)
    lambda_cap: float = 0.0              # B1: teto λ do bónus semântico (bounded/calibrated)
    log_candidates: bool = False         # B1: instrumentação de todos os candidatos (sem efeito nas decisões)
    b2c: bool = False                    # B2-C: fallback estatístico local + corrente RNG semântica separada
    coherent: bool = False               # amostragem ontologicamente coerente (consultas no espaço original + transformador ajustado no treino)
    seed_offset: int = 0                 # réplicas da árvore: random_state = semente mestra + offset (mesma divisão, oráculo e orçamento)


def default_arms(cfg: BenchmarkConfig) -> List[ArmSpec]:
    """Benchmark principal A–F (mesmo split, mesmo FrozenOracle, mesma configuração estrutural):
    A MLP/FrozenOracle; B C4.5 canónico (rótulos reais); C TREPAN Original; D Reloaded Core (sem informação ontológica, com todos os
    mecanismos não semânticos do Reloaded); E Reloaded + OWL; F Reloaded + OWL permutada (controlo negativo).
    Os braços que usam OUTRO oráculo ficam fora da comparação principal (role=different_oracle_experiment)."""
    arms = [
        ArmSpec("mlp_original", "mlp", "A: MLP / FrozenOracle (espaço original)", group="A"),
        ArmSpec("c45", "c45", "B: C4.5 canónico treinado nos rótulos reais", group="B"),
        ArmSpec("trepan_original", "trepan_original", "C: TREPAN Original -> FrozenOracle", oracle="mlp_original", group="C"),
        ArmSpec("reloaded_core", "trepan_reloaded",
                "D: TREPAN Reloaded Core -> FrozenOracle: SEM informação ontológica; mecanismos não semânticos ativos",
                oracle="mlp_original", semantic="none", lam=1.0, group="D"),
        ArmSpec("reloaded_owl_full", "trepan_reloaded", "E: TREPAN Reloaded + OWL real (features, score, projetor) -> FrozenOracle",
                tree_space="enr", oracle="mlp_original", semantic="real", lam=1.0, needs_semantic=True, group="E"),
        ArmSpec("reloaded_owl_shuffled", "trepan_reloaded", "F: CONTROLO NEGATIVO: Reloaded + OWL permutada -> FrozenOracle",
                tree_space="enr", oracle="mlp_original", semantic="shuffled", lam=1.0, needs_semantic=True, group="F", control=True),
        # ---- experiência separada: OUTRO oráculo (a fidelity não é comparável com A–F)
        ArmSpec("mlp_ontological", "mlp", "different_oracle_experiment: MLP treinado no espaço enriquecido (OWL real)", tree_space="enr",
                needs_semantic=True, role="different_oracle_experiment"),
        ArmSpec("reloaded_e2e", "trepan_reloaded",
                "different_oracle_experiment: Reloaded + OWL real -> oráculo seleccionado pelo gate (pode ser outro MLP)",
                tree_space="enr", oracle="selected", semantic="real", lam=1.0, needs_semantic=True, role="different_oracle_experiment"),
        # ---- decomposição secundária do efeito semântico (claramente identificada)
        ArmSpec("reloaded_semantic_score", "trepan_reloaded", "ablation: Reloaded + score semântico (features originais) -> FrozenOracle",
                oracle="mlp_original", semantic="real", lam=1.0, needs_semantic=True, role="ablation"),
        ArmSpec("reloaded_owl_features", "trepan_reloaded", "ablation: Reloaded + features OWL, sem score semântico (λ=0) -> FrozenOracle",
                tree_space="enr", oracle="mlp_original", semantic="real", lam=0.0, needs_semantic=True, role="ablation"),
    ]
    if cfg.extra_ablations:
        arms += [
            ArmSpec("trepan_original_no_mofn", "trepan_original", "TREPAN Original sem m-of-n (max_n=1)", oracle="mlp_original", max_n=1, role="ablation"),
            ArmSpec("reloaded_owl_full_no_mofn", "trepan_reloaded", "Reloaded OWL completa sem m-of-n", tree_space="enr", oracle="mlp_original",
                    semantic="real", lam=1.0, max_n=1, needs_semantic=True, role="ablation"),
            ArmSpec("reloaded_owl_full_no_active_queries", "trepan_reloaded", "Reloaded OWL completa sem active queries", tree_space="enr",
                    oracle="mlp_original", semantic="real", lam=1.0, active_queries=False, needs_semantic=True, role="ablation"),
            ArmSpec("reloaded_owl_full_no_error_focus", "trepan_reloaded", "Reloaded OWL completa sem refinamento focado no erro", tree_space="enr",
                    oracle="mlp_original", semantic="real", lam=1.0, error_focus=False, needs_semantic=True, role="ablation"),
        ]
    for lam in cfg.semantic_lambdas:
        if float(lam) not in (0.0, 1.0):
            arms.append(ArmSpec(f"reloaded_owl_full_lambda{lam:g}", "trepan_reloaded", f"Sensibilidade λ={lam:g}", tree_space="enr",
                                oracle="mlp_original", semantic="real", lam=float(lam), needs_semantic=True, role="sensitivity"))
    if cfg.b1_calibrations:      # E reproduzido com instrumentação (deve ser bit-a-bit E): escalas reais do score histórico
        arms.append(ArmSpec("b1_legacy_logged", "trepan_reloaded", "B1 referência: E com log de candidatos (score histórico)", tree_space="enr",
                            oracle="mlp_original", semantic="real", lam=1.0, needs_semantic=True, role="b1_variant", group="B1", log_candidates=True))
    for cal in cfg.b1_calibrations:
        lams = (0.0,) if cal == "tiebreak" else tuple(float(v) for v in cfg.b1_lambdas)
        for lam in lams:
            tag = "b1_tiebreak" if cal == "tiebreak" else f"b1_{cal}_l{lam:g}".replace(".", "p")
            arms.append(ArmSpec(tag, "trepan_reloaded", f"B1 {cal} (λcap={lam:g}): Reloaded + OWL real, score calibrado -> FrozenOracle",
                                tree_space="enr", oracle="mlp_original", semantic="real", lam=1.0, needs_semantic=True, role="b1_variant",
                                group="B1", calibration=cal, lambda_cap=lam))
            arms.append(ArmSpec(tag + "_shuf", "trepan_reloaded", f"B1 {cal} (λcap={lam:g}): CONTROLO NEGATIVO com OWL permutada",
                                tree_space="enr", oracle="mlp_original", semantic="shuffled", lam=1.0, needs_semantic=True, role="b1_variant",
                                group="B1", control=True, calibration=cal, lambda_cap=lam))
    if cfg.b2c_pilot:
        arms.append(ArmSpec("trepan_original_enr", "trepan_original", "B2-C referência: TREPAN Original na MESMA representação enriquecida (Original equivalente)",
                            tree_space="enr", oracle="mlp_original", needs_semantic=True, role="b2c_reference", group="B2C"))
        for tag, cal, lam in (("legacy", None, 0.0), ("tiebreak", "tiebreak", 0.0), ("calibrated_l0p2", "calibrated", 0.2), ("calibrated_l0p4", "calibrated", 0.4)):
            if cal is not None:        # contrapartida SEM B2-C (mesmo id que em B1 ⇒ comparável com a campanha B1); o histórico é o braço E
                arms.append(ArmSpec(f"b1_{tag}", "trepan_reloaded", f"B1 {tag}: Reloaded + OWL real -> FrozenOracle (sem B2-C)", tree_space="enr",
                                    oracle="mlp_original", semantic="real", lam=1.0, needs_semantic=True, role="b1_variant", group="B2C",
                                    calibration=cal, lambda_cap=lam))
            for sem, suffix, ctrl in (("real", "", False), ("shuffled", "_shuf", True)):
                arms.append(ArmSpec(f"b2c_{tag}{suffix}", "trepan_reloaded",
                                    f"B2-C + B1 {tag}: Reloaded + OWL {'real' if not ctrl else 'PERMUTADA (controlo negativo)'} com fallback estatístico local",
                                    tree_space="enr", oracle="mlp_original", semantic=sem, lam=1.0, needs_semantic=True, role="b2c_variant",
                                    group="B2C", control=ctrl, calibration=cal, lambda_cap=lam, b2c=True))
    if cfg.coherent_pilot:
        mk = lambda aid, desc, **kw: ArmSpec(aid, "trepan_reloaded", desc, tree_space="enr", oracle="mlp_original", needs_semantic=True,
                                              role="coherent_variant", group="COH", **kw)
        arms += [
            ArmSpec("trepan_original_enr", "trepan_original", "referência: TREPAN Original na MESMA representação enriquecida (amostragem marginal)",
                    tree_space="enr", oracle="mlp_original", needs_semantic=True, role="coherent_reference", group="COH"),
            mk("hist_active_off", "F: OWL, amostragem histórica, consultas ativas desligadas", semantic="real", lam=1.0, active_queries=False),
            mk("coh_full", "D: OWL, amostragem coerente, consultas ativas ligadas", semantic="real", lam=1.0, coherent=True),
            mk("coh_active_off", "E: OWL, amostragem coerente, consultas ativas desligadas", semantic="real", lam=1.0, active_queries=False, coherent=True),
            mk("coh_features", "OWL, amostragem coerente, só representação (λ=0)", semantic="real", lam=0.0, coherent=True),
            mk("coh_full_shuf", "G: CONTROLO ontologia permutada, amostragem coerente, consultas ativas", semantic="shuffled", lam=1.0, coherent=True, control=True),
            mk("coh_active_off_shuf", "G: CONTROLO ontologia permutada, amostragem coerente, ativas desligadas", semantic="shuffled", lam=1.0,
               active_queries=False, coherent=True, control=True),
            mk("conv_coh", "H: CONTROLO engenharia convencional de features (sem ontologia), amostragem coerente, só representação", semantic="conventional",
               lam=0.0, coherent=True, control=True),
        ]
    return arms


NOT_APPLICABLE_ABLATIONS = {
    "sem_reasoner": "o reasoner é pré-requisito do quality gate OWL; desligá-lo invalida a ontologia (não exposto como switch).",
    "sem_relational_features": "o OntologyProcessor não expõe um switch independente para features relacionais.",
    "sem_aggregates": "idem: agregados são gerados no mesmo passo que as demais features derivadas.",
    "sem_constraints": "constraints de domínio só actuam na geração de queries do extractor da GUI (não neste runner).",
    "sem_semantic_pruning": "o Reloaded actual não implementa poda semântica (só colapso de subárvores idênticas).",
}


# ------------------------------------------------------------------------------------- MLP helpers
def fit_mlp(X, y, seed: int, trials: int = 0, inner_splits: int = 3):
    """MLP com a MESMA rotina e orçamento para original e ontológico. trials>0: pesquisa aleatória por CV interna."""
    t0 = time.perf_counter()
    info: Dict[str, Any] = {"trials": int(trials), "selection": "adaptive_factory_default"}
    if trials > 0:
        rng = np.random.default_rng(seed)
        grid = [dict(hidden_layer_sizes=h, alpha=a) for h in [(16,), (32,), (32, 16), (64, 32)] for a in (1e-4, 1e-3, 1e-2)]
        picks = [grid[i] for i in rng.choice(len(grid), size=min(trials, len(grid)), replace=False)]
        best, best_score = None, -1.0
        for cfg in picks:
            scores = []
            for tr, va in inner_folds(y, n_splits=inner_splits, seed=seed):
                m = build_mlp_for_data(X[tr], y[tr], random_state=seed, **cfg).fit(X[tr], y[tr])
                scores.append(balanced_accuracy_score(y[va], m.predict(X[va])))
            if np.mean(scores) > best_score:
                best, best_score = cfg, float(np.mean(scores))
        info.update(selection="random_search_inner_cv", chosen=str(best), inner_cv_balanced_accuracy=best_score)
        model = build_mlp_for_data(X, y, random_state=seed, **best).fit(X, y)
    else:
        model = build_mlp_for_data(X, y, random_state=seed).fit(X, y)
    info["train_time"] = time.perf_counter() - t0
    return model, info


def _enriched(ctx, X, tag: str):
    """Matriz enriquecida de um contexto semântico, calculada UMA vez por (contexto, partição). A transformação é determinística e
    o array é entregue só de leitura: qualquer escrita in-place falharia em vez de corromper silenciosamente o valor em cache."""
    cache = ctx.__dict__.setdefault("_enrich_cache", {})
    hit = cache.get(tag)
    if hit is None or hit[0] is not X:
        out = ctx.enrich(X)
        out.flags.writeable = False
        hit = cache[tag] = (X, out)
    return hit[1]


def select_oracle(X_train, X_train_enriched, y_train, *, seed: int, margin: float, inner_splits: int = 3) -> Dict[str, Any]:
    """Gate do professor: usa APENAS treino (CV interna). Não recebe, por construção, nenhum dado de teste."""
    res = {"gate_margin": float(margin), "available": X_train_enriched is not None}
    if X_train_enriched is None:
        res.update(accepted=False, reason="semântica indisponível")
        return res
    so, se = [], []
    for tr, va in inner_folds(y_train, n_splits=inner_splits, seed=seed):
        mo = build_mlp_for_data(X_train[tr], y_train[tr], random_state=seed).fit(X_train[tr], y_train[tr])
        me = build_mlp_for_data(X_train_enriched[tr], y_train[tr], random_state=seed).fit(X_train_enriched[tr], y_train[tr])
        so.append(balanced_accuracy_score(y_train[va], mo.predict(X_train[va])))
        se.append(balanced_accuracy_score(y_train[va], me.predict(X_train_enriched[va])))
    gain = float(np.mean(se) - np.mean(so))
    res.update(inner_cv_original=float(np.mean(so)), inner_cv_ontological=float(np.mean(se)), inner_cv_gain=gain,
               accepted=bool(gain > margin), reason=f"ganho CV interno {gain:+.4f} {'>' if gain > margin else '<='} margem {margin}")
    return res


@dataclass
class BenchmarkResult:
    dataset: str
    config: Dict[str, Any]
    rows: List[Dict[str, Any]]
    predictions: pd.DataFrame
    splits: List[Dict[str, Any]]
    semantic_report: List[Dict[str, Any]]
    skipped: List[Dict[str, Any]]
    dataset_hash: str = ""
    ontology_hash: str = "none"
    n_samples: int = 0
    n_features: int = 0
    n_classes: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    arms: List[Dict[str, Any]] = field(default_factory=list)
    experiment_id: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class BenchmarkRunner:
    """Executa o protocolo para QUALQUER dataset. A ontologia é opcional (caminho OWL ou provider)."""

    def __init__(self, config: BenchmarkConfig = BenchmarkConfig(), arms: Optional[List[ArmSpec]] = None, verbose: bool = False):
        self.cfg = config
        self.arms = arms or [a for a in default_arms(config) if config.different_oracle_experiment or a.role != "different_oracle_experiment"]
        self._ontology_hash = "none"
        self.verbose = verbose

    # ----------------------------------------------------------------------------- public
    def run(self, dataset: Dataset, ontology=None) -> BenchmarkResult:
        provider = self._provider(ontology)
        ontology_hash = mf.hash_file(ontology) if isinstance(ontology, (str, Path)) else (
            mf.stable_hash({"provider": getattr(ontology, "name", "none")}) if ontology is not None else "none")
        ds_hash = mf.hash_dataset(dataset.X, dataset.y, dataset.feature_names)
        self._ontology_hash, self._dataset_hash = ontology_hash, ds_hash
        self._dataset_content_hash = mf.hash_dataset_content(dataset.X, dataset.y)
        splits = make_splits(dataset.y, scheme=self.cfg.scheme, seeds=self.cfg.seeds, test_size=self.cfg.test_size,
                             n_splits=self.cfg.n_splits, n_repeats=self.cfg.n_repeats, base_seed=self.cfg.base_seed)
        rows: List[Dict[str, Any]] = []
        pred_frames: List[pd.DataFrame] = []
        sem_report: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        split_info = []
        for sp in splits:
            assert_disjoint(sp)
            r, p, s, k = self._run_split(dataset, sp, provider)
            rows += r; sem_report.append(s); skipped += k
            if p is not None:
                pred_frames.append(p)
            split_info.append({"split_id": sp.split_id, "seed": sp.seed, "repeat": sp.repeat, "fold": sp.fold,
                               "split_hash": sp.split_hash, "n_train": sp.n_train, "n_test": sp.n_test, "scheme": sp.scheme,
                               "stratified": sp.stratified})
        split_hash = mf.stable_hash([s["split_hash"] for s in split_info])
        cfg_dict = self.cfg.to_dict()
        counts = {str(k): int(v) for k, v in zip(*np.unique(dataset.y, return_counts=True))}
        exp_id = f"{time.strftime('%Y%m%dT%H%M%S')}_{dataset.name}_{mf.stable_hash(cfg_dict)[:8]}"
        manifest = mf.build_manifest(experiment_id=exp_id, dataset_name=dataset.name, dataset_hash=ds_hash,
                                     ontology_hash=ontology_hash, config=cfg_dict, seeds=[s["seed"] for s in split_info],
                                     split_hash=split_hash, extra={"scheme": self.cfg.scheme,
                                                                    "arms": [a.arm_id for a in self.arms]})
        preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
        return BenchmarkResult(dataset.name, cfg_dict, rows, preds, split_info, sem_report, skipped, ds_hash, ontology_hash,
                               len(dataset.y), dataset.X.shape[1], len(counts), counts, [asdict(a) for a in self.arms],
                               exp_id, manifest)

    # ----------------------------------------------------------------------------- internals
    def _provider(self, ontology):
        if ontology is None:
            return NoSemanticProvider()
        if isinstance(ontology, (str, Path)):
            return OwlSemanticProvider(str(ontology), self.cfg.reasoner_engine, self.cfg.onto_weight)
        return ontology   # provider programático (ex.: GroupSemanticProvider)

    def _budget(self, n_train: int) -> Dict[str, Any]:
        b = self.cfg.tree
        min_sample = b.min_sample if b.min_sample is not None else max(n_train, min(1000, max(120, 3 * n_train)))
        max_queries = b.max_queries if b.max_queries is not None else b.max_nodes * min_sample
        return dict(min_sample=int(min_sample), max_queries=int(max_queries), max_nodes=b.max_nodes, max_depth=b.max_depth,
                    max_n=b.max_n, beam_width=b.beam_width, min_samples_leaf=b.min_samples_leaf,
                    max_features_per_node=b.max_features_per_node, purity_epsilon=0.05)

    STRUCTURE_KEYS = ("min_sample", "max_queries", "max_nodes", "max_depth", "max_n", "beam_width", "min_samples_leaf",
                      "max_features_per_node", "purity_epsilon")

    def _structural_protocol(self, Xtr, ytr, frozen_oracle, feature_names, seed: int, n_train: int):
        """Configuração estrutural COMUM (C, D, E, F), ONTOLOGY-BLIND: escolhida só no treino pelo tuning científico congelado,
        que ajusta apenas o TREPAN Original contra o FrozenOracle e NÃO recebe pesos, grupos, relatedness nem grafo ontológico.
        Devolve (budget, relatório). O relatório prova que a ontologia não interveio na escolha."""
        budget = self._budget(n_train)
        report: Dict[str, Any] = {"structural_tuning_ontology_blind": True, "enabled": bool(self.cfg.structure_tuning),
                                  "semantic_inputs_given_to_tuning": False, "test_used": False,
                                  "tuning_oracle_id": frozen_oracle.oracle_id}
        if not self.cfg.structure_tuning:
            report.update(source="fixed_tree_budget", selected={k: budget[k] for k in self.STRUCTURE_KEYS})
            return budget, report
        base = ControlledTrepanConfig(
            max_nodes=budget["max_nodes"], max_depth=budget["max_depth"], min_samples_leaf=budget["min_samples_leaf"],
            min_sample=budget["min_sample"], max_n=budget["max_n"], beam_width=budget["beam_width"],
            max_features_per_node=min(budget["max_features_per_node"], max(1, Xtr.shape[1])), max_queries=budget["max_queries"],
            random_state=seed)
        search = self.cfg.structure_search or ScientificTrepanSearchConfig(cv_folds=3, cv_repeats=5)
        # ``run_semantic_stage=False`` (abaixo): a etapa semântica do tuning (candidatos Reloaded com pesos neutros) não é consumida pelo
        # protocolo estrutural, que usa só ``common_capacity`` e as seleções de estrutura/capacidade, calculadas ANTES dela. Ignorá-la
        # evita ajustes Reloaded sem efeito no resultado. Genérico: não depende do dataset.
        t0 = time.perf_counter()
        try:
            with frozen_oracle.scope("structural_tuning"):
                tuned = tune_scientific_trepan(Xtr, ytr, oracle=frozen_oracle, feature_names=feature_names, base_config=base,
                                               search=search, run_semantic_stage=False)            # SEM semantic_feature_* / ontology_graph
            common = tuned["common_capacity"]
            budget = {k: (common[k] if k in common else budget[k]) for k in self.STRUCTURE_KEYS}
            sel = tuned.get("structure_selection") or {}
            report.update(source="scientific_tuning_frozen", selected={k: budget[k] for k in self.STRUCTURE_KEYS},
                          structure_selected=tuned.get("structure_selected"), tuning_status=tuned.get("tuning_status"),
                          status_reason=sel.get("status_reason"), selection_basis=sel.get("selection_basis"),
                          selected_config_full_cv=sel.get("selected_config_full_cv"),
                          initial_node_grid=tuned.get("initial_node_grid"), final_node_grid=tuned.get("final_node_grid"),
                          expansion_stop_reason=tuned.get("expansion_stop_reason"), fraction_at_node_cap=tuned.get("fraction_at_node_cap"),
                          cv_plan=tuned.get("cv_plan"), test_used_for_selection=bool(tuned.get("test_used_for_selection", False)),
                          tuning_time_s=time.perf_counter() - t0)
            hist = {h["label"]: h for h in (tuned.get("structure_history") or [])}
            report["engineering_profile"] = tuned.get("engineering_profile")
            report["candidate_count"] = int(len(hist))
            report["number_cv_fits"] = int(sum(len(h.get("per_split") or []) for h in (tuned.get("structure_history") or [])))
            report["number_capacity_fits"] = int(sum(len(h.get("per_split") or []) for h in (tuned.get("capacity_history") or [])
                                                     if h.get("stage") == "capacity"))
            lab = sel.get("selected_config_full_cv")
            if lab in hist and hist[lab].get("stats"):
                report["oof_fidelity_mean"] = float(hist[lab]["stats"]["fidelity_mean"])
        except Exception as exc:                  # o tuning não derruba o benchmark: usa o orçamento fixo e regista a falha
            report.update(source="fixed_tree_budget_after_tuning_failure", failed=f"{type(exc).__name__}: {exc}",
                          selected={k: budget[k] for k in self.STRUCTURE_KEYS})
        return budget, report

    def _run_split(self, ds: Dataset, sp: SplitSpec, provider):
        cfg = self.cfg
        timer = StageTimer()
        tuning_executions_before = int(_tuning_module.TUNING_EXECUTIONS)
        reasoner_calls_before = int(getattr(provider, "n_reasoner_calls", 0))
        seed = int(sp.seed) + 1000 * int(sp.repeat) + int(sp.fold)
        with timer.stage("preprocessing_time"):
            Xtr, ytr = ds.X[sp.train_idx], ds.y[sp.train_idx]
            Xte, yte = ds.X[sp.test_idx], ds.y[sp.test_idx]
            labels = ds.class_labels
            minority = minority_class(ytr, labels)            # só do treino
        guard = EvaluationProtocolGuard(run_id=f"{ds.name}:{sp.split_id}")
        guard.record_selection(PartitionRole.TRAIN, "fit_all_models_on_train", split_hash=sp.split_hash)

        # ---- semântica (ajustada só no treino)
        with timer.stage("ontology_total_time"):
            ctx_real = provider.build(Xtr, ds.feature_names, seed)
        with timer.stage("ontology_shuffled_build_time"):
            ctx_shuf = ShuffledSemanticProvider(provider).from_context(ctx_real, seed) if ctx_real.available else ctx_real
        self._ctx_variants = {}
        if cfg.causal_pilot and ctx_real.available:
            for mode in ("structure", "features"):
                self._ctx_variants[mode] = ShuffledSemanticProvider(provider).from_context(ctx_real, seed, mode=mode)
        self._ctx_conv = None
        if (cfg.coherent_pilot or cfg.causal_pilot) and ctx_real.available:
            from core.benchmark.semantic import ConventionalFeatureProvider
            conv = ConventionalFeatureProvider(len(ctx_real.onto_idx)).build(Xtr, ds.feature_names, seed)
            self._ctx_conv = conv if conv.available else None
        sem = {"split_id": sp.split_id, "provider": ctx_real.provider, "semantic_available": bool(ctx_real.available),
               "ontology_valid": ctx_real.ontology_valid, "reason": ctx_real.reason,
               "n_derived_features": len(ctx_real.onto_idx), "semantic_time": ctx_real.semantic_time,
               "reasoner_time": ctx_real.reasoner_time, "info": ctx_real.info,
               "real_structure_signature": ctx_real.structure_signature() if ctx_real.available else None,
               "shuffled_structure_signature": ctx_shuf.structure_signature() if ctx_shuf.available else None}

        # ---- MLPs (mesmo procedimento e orçamento)
        with timer.stage("mlp_training_time"):
            mlp_o, info_o = fit_mlp(Xtr, ytr, seed, cfg.mlp_trials, cfg.inner_cv_splits)
        mlp_e = info_e = None
        Xtr_enr = Xte_enr = None
        if ctx_real.available and cfg.different_oracle_experiment:
            with timer.stage("mlp_ontological_training_time"):
                Xtr_enr, Xte_enr = ctx_real.enrich(Xtr), ctx_real.enrich(Xte)
                mlp_e, info_e = fit_mlp(Xtr_enr, ytr, seed, cfg.mlp_trials, cfg.inner_cv_splits)
        # ---- contrato do oráculo: o MLP é CONGELADO (hash dos pesos = oracle_id) e é exatamente este objeto que todas as
        # árvores do split consultam; o oráculo ontológico (opcional) é outro objeto, identificado como tal.
        with timer.stage("oracle_freeze_time"):
            fo = freeze_oracle(mlp_o, Xtr, builder="benchmark_mlp_original")
            fe = freeze_oracle(mlp_e, Xtr_enr, builder="benchmark_mlp_ontological") if mlp_e is not None else None
        guard.record_selection(PartitionRole.VALIDATION, "oracle_gate_inner_cv_on_train_only", folds=cfg.inner_cv_splits)
        with timer.stage("oracle_gate_time"):
            gate = select_oracle(Xtr, Xtr_enr, ytr, seed=seed, margin=cfg.oracle_gate_margin, inner_splits=cfg.inner_cv_splits)
        sem.update(mlp_enrichment_accepted=bool(gate.get("accepted")), oracle_gate=gate,
                   trepan_semantics_available=bool(ctx_real.available))

        # ---- predições dos oráculos no conjunto de avaliação (cada um no SEU espaço)
        oracle_preds = {"mlp_original": np.asarray(mlp_o.predict(Xte))}
        acc_o = float(np.mean(oracle_preds["mlp_original"] == yte))
        infos = {"mlp_original": OracleInfo(ORACLE_ORIGINAL, "MLPClassifier(original features)", Xtr.shape[1],
                                            f"sklearn-pipeline;seed={seed};oracle_id={fo.oracle_id}", acc_o)}
        if mlp_e is not None:
            oracle_preds["mlp_ontological"] = np.asarray(mlp_e.predict(Xte_enr))
            infos["mlp_ontological"] = OracleInfo(ORACLE_ONTOLOGICAL, "MLPClassifier(enriched features)", Xtr_enr.shape[1],
                                                  f"sklearn-pipeline;seed={seed};oracle_id={fe.oracle_id}", float(np.mean(oracle_preds["mlp_ontological"] == yte)))
        selected = "mlp_ontological" if (gate.get("accepted") and mlp_e is not None) else "mlp_original"
        sem["selected_oracle"] = selected

        with timer.stage("tuning_time"):
            budget, structural = self._structural_protocol(Xtr, ytr, fo, ds.feature_names, seed, sp.n_train)
        sem["structural_protocol"] = structural
        oracle_train_pred = np.asarray(mlp_o.predict(Xtr))                 # fidelity de TREINO (leitura direta, sem contar queries)
        rows, preds, skipped = [], {}, []
        prep = preprocessing_record(Xtr, ds.feature_names, sp.train_idx)
        sem["preprocessing"] = prep
        if ctx_shuf.available and ctx_shuf is not ctx_real:
            sem["negative_control"] = {k: ctx_shuf.info.get(k) for k in ("shuffle_seed", "original_ontology_hash", "shuffled_ontology_hash",
                                                                         "counts_before", "counts_after", "n_ontology_graph_nodes")}
        base = dict(preprocessing_id=prep["preprocessing_id"], scientific_preprocessing_id=prep["scientific_preprocessing_id"],
                    dataset_content_hash=getattr(self, "_dataset_content_hash", None), base_representation_hash=prep["train_matrix_hash"],
                    dataset_hash=getattr(self, "_dataset_hash", None), config_hash=mf.stable_hash(cfg.to_dict()),
                    dataset=ds.name, split_id=sp.split_id, seed=int(sp.seed), repeat=sp.repeat, fold=sp.fold, split_hash=sp.split_hash,
                    scheme=sp.scheme, n_train=sp.n_train, n_test=sp.n_test, minority_label=str(minority))
        c45_model = None
        for spec in self.arms:
            if spec.needs_semantic and not ctx_real.available:
                skipped.append({"split_id": sp.split_id, "arm": spec.arm_id, "reason": "semantic_available=false: " + ctx_real.reason})
                continue
            t_arm = time.perf_counter()
            try:
                row, pred = self._run_arm(spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                                          oracle_preds, infos, selected, budget, seed, labels, minority, fo, fe,
                                          oracle_train_pred=oracle_train_pred, structural=structural)
            except Exception as exc:   # um braço falhado não derruba o benchmark: fica registado
                skipped.append({"split_id": sp.split_id, "arm": spec.arm_id, "reason": f"erro: {type(exc).__name__}: {exc}"})
                continue
            arm_seconds = time.perf_counter() - t_arm
            fit_seconds = float(row.get("tree_training_time") or row.get("mlp_training_time") or 0.0)
            timer.add(ARM_TIME_KEY.get(spec.arm_id, f"{spec.arm_id}_time"), arm_seconds)
            timer.add("metrics_time", max(0.0, arm_seconds - fit_seconds))      # avaliação, estrutura, gate (tudo o que não é treino)
            row["arm_time_s"] = arm_seconds
            row.update(base); row.update(arm=spec.arm_id, family=spec.family, role=spec.role, description=spec.description,
                                         benchmark_group=spec.group, arm_role=spec.role,
                                         semantic_source=(spec.semantic if spec.semantic != "none" else "none"),
                                         semantic_available=bool(ctx_real.available), mlp_enrichment_accepted=sem["mlp_enrichment_accepted"])
            rows.append(row); preds[spec.arm_id] = pred
        sem["oracle_contract"] = self._verify_oracle_contract(rows, fo, fe)
        guard.record_final_evaluation(PartitionRole.TEST, "final_metrics_all_arms_once", n_test=sp.n_test)
        sem["protocol_audit"] = guard.audit()
        # o tuning estrutural é UMA decisão ontology-blind por unidade (split); nenhum braço o repete silenciosamente
        sem["tuning_execution_count"] = int(_tuning_module.TUNING_EXECUTIONS) - tuning_executions_before
        for r in rows:
            r["tuning_execution_count"] = sem["tuning_execution_count"]
        timing = timer.report()
        timing["ontology_mapping_time"] = float(ctx_real.semantic_time)
        timing["reasoning_time"] = float(ctx_real.reasoner_time)
        sem["timing"] = timing                                    # tempo por estágio (s); serialization_time/total final em run.py
        n_tree_arms = sum(1 for r in rows if r.get("family") in ("trepan_original", "trepan_reloaded"))
        cv_fits = int(structural.get("number_cv_fits", 0)) + int(structural.get("number_capacity_fits", 0))
        sem["work"] = {
            "n_samples": int(len(ds.y)), "n_train": int(sp.n_train), "n_test": int(sp.n_test), "n_features_raw": int(Xtr.shape[1]),
            "n_features_processed": int(ctx_real.n_features if ctx_real.available else Xtr.shape[1]), "n_classes": int(len(labels)),
            "number_cv_fits": cv_fits, "number_trepan_fits": cv_fits + n_tree_arms, "candidate_count": int(structural.get("candidate_count", 0)),
            # oracle_query_samples = nº de AMOSTRAS consultadas (métrica científica); oracle_predict_calls = chamadas Python (só diagnóstico)
            "oracle_query_samples_per_scope": {k: int(v["queries"]) for k, v in fo.calls.items()},
            "oracle_predict_calls_per_scope": {k: int(v["calls"]) for k, v in fo.calls.items()},
            "oracle_queries_per_scope": {k: int(v["queries"]) for k, v in fo.calls.items()},
            "oracle_calls_per_scope": {k: int(v["calls"]) for k, v in fo.calls.items()},
            "synthetic_queries_per_arm": {r["arm"]: int(r["membership_queries"]) for r in rows if r.get("membership_queries") is not None},
            "semantic_feature_count": int(len(ctx_real.onto_idx)),
            "number_reasoner_calls": int(getattr(provider, "n_reasoner_calls", 0)) - reasoner_calls_before}
        frame = None
        if cfg.save_predictions:
            data = {"dataset": ds.name, "split_id": sp.split_id, "seed": int(sp.seed), "test_row_index": sp.test_idx,
                    "y_real": yte}
            for k, v in oracle_preds.items():
                data[f"oraclepred__{infos[k].name}"] = v
            for k, v in preds.items():
                data[f"pred__{k}"] = v
            frame = pd.DataFrame(data)
        return rows, frame, sem, skipped

    @staticmethod
    def _verify_oracle_contract(rows, fo, fe) -> Dict[str, Any]:
        """Prova, por split, que todas as árvores do oráculo partilhado consultaram EXATAMENTE o mesmo modelo congelado."""
        shared = [r for r in rows if r.get("oracle_scope") == "shared_frozen_oracle"]
        ids = {r["oracle_id"] for r in shared}
        if ids and ids != {fo.oracle_id}:
            raise OracleContractViolation(f"Árvores do oráculo partilhado com oracle_id distintos: {sorted(ids)}")
        fo.verify_unchanged()
        if fe is not None:
            fe.verify_unchanged()
        return {"oracle_id_original": fo.oracle_id, "oracle_id_ontological": None if fe is None else fe.oracle_id,
                "shared_oracle_arms": sorted(r["arm"] if "arm" in r else "?" for r in shared),
                "single_oracle_for_shared_arms": True, "unchanged_after": True,
                "queries_per_scope": {k: v["queries"] for k, v in fo.calls.items()}}

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        cfg = self.cfg
        row: Dict[str, Any] = {"mlp_training_time": None, "tree_training_time": None, "query_time": None,
                               "semantic_processing_time": 0.0, "reasoner_time": 0.0, "counterfactual_time": None}
        ctx = ctx_shuf if spec.semantic == "shuffled" else (getattr(self, "_ctx_conv", None) if spec.semantic == "conventional" else
                                                            (getattr(self, "_ctx_variants", {}).get(spec.semantic.split("_", 1)[1]) if spec.semantic in ("shuffled_structure", "shuffled_features") else ctx_real))
        if ctx is None:
            raise RuntimeError("contexto de features convencionais indisponível para este split")
        if spec.family == "mlp":
            model, info = (mlp_o, info_o) if spec.arm_id == "mlp_original" else (mlp_e, info_e)
            pred = np.asarray(model.predict(Xte if spec.arm_id == "mlp_original" else Xte_enr))
            row.update(evaluate_model(y_real=yte, prediction=pred, labels=labels, minority_label=minority))
            row.update(oracle_name=None, oracle_type=None, oracle_feature_space=None, oracle_version=None,
                       oracle_accuracy_real_labels=None, mlp_training_time=info["train_time"], mlp_selection=info["selection"],
                       mlp_trials=info["trials"], feature_space="enriched" if spec.arm_id == "mlp_ontological" else "original",
                       oracle_id=(fo.oracle_id if spec.arm_id == "mlp_original" else getattr(fe, "oracle_id", None)),
                       oracle_scope="frozen_oracle_model_itself")
            if spec.arm_id == "mlp_ontological":
                row["semantic_processing_time"], row["reasoner_time"] = ctx_real.semantic_time, ctx_real.reasoner_time
            return row, pred
        if spec.family == "c45":
            # B: C4.5 CANÓNICO (poda e configuração normais; sem teto artificial de nós), treinado SÓ nos rótulos reais.
            t0 = time.perf_counter()
            model = C45Classifier(confidence_factor=0.25, min_samples_leaf=2, random_state=seed).fit(Xtr, ytr)  # SÓ rótulos reais
            row["tree_training_time"] = time.perf_counter() - t0
            pred = np.asarray(model.predict(Xte))
            info = infos["mlp_original"]
            # Fidelity do C4.5 contra o MESMO FrozenOracle (não é o seu alvo de treino; permite comparar a capacidade de imitar o MLP).
            row.update(evaluate_model(y_real=yte, prediction=pred, labels=labels, minority_label=minority, oracle=info,
                                      oracle_prediction=oracle_preds["mlp_original"]))
            row.update(oracle_name=info.name, oracle_type=info.type, oracle_feature_space=info.feature_space,
                       oracle_version=info.version, oracle_accuracy_real_labels=info.accuracy_real_labels,
                       feature_space="original", uses_oracle=False, uses_real_labels_for_training=True,
                       oracle_id=None, oracle_scope="no_oracle_real_labels", fidelity_oracle_id=fo.oracle_id,
                       fidelity_train=float(np.mean(np.asarray(model.predict(Xtr)) == oracle_train_pred)),
                       c45_canonical=True, c45_node_cap=None, c45_algorithm=C45Classifier.algorithm_name,
                       c45_is_native=bool(C45Classifier.is_c45_native), c45_confidence_factor=0.25, c45_min_samples_leaf=2,
                       c45_pruning="pessimistic_error_subtree_replacement" + ("_and_raising" if model.subtree_raising else ""))
            cx = c45_complexity(model)
            row.update(self._complexity(cx, 0))
            row.update(structure_columns(c45_structure(model, ds.feature_names, np.std(Xtr, axis=0))))
            return row, pred

        # ---- árvores TREPAN
        key = selected if spec.oracle == "selected" else spec.oracle
        info = infos[key]
        use_enr = spec.tree_space == "enr"
        if key == "mlp_original":
            oracle = OriginalOracleProjection(fo, ctx.orig_idx) if use_enr else fo      # oráculo CONGELADO e partilhado
        else:
            oracle = fe                              # o oráculo ontológico (outro modelo, congelado) opera no espaço enriquecido
            if not use_enr:
                raise ValueError("MLP Ontológico só pode ser oráculo de uma árvore no espaço enriquecido.")
        X_fit = _enriched(ctx, Xtr, "train") if use_enr else Xtr
        names = ctx.enriched_names if use_enr else ds.feature_names
        common = dict(budget, random_state=seed + int(spec.seed_offset))
        if spec.max_n is not None:
            common["max_n"] = spec.max_n
        frozen = fo if key == "mlp_original" else fe
        scope_cm = frozen.scope(spec.arm_id)
        t0 = time.perf_counter()
        with scope_cm:
            if spec.family == "trepan_original":
                tree = TrepanOriginalClassifier(**common).fit(X_fit, oracle=oracle, feature_names=names)
            else:
                # λ escala TODOS os canais semânticos (alpha, beta, expoente do peso, força de grupo): λ=0 => semântica OFF
                # O espelhamento (substituir o Reloaded por um Original quando a ontologia não tem efeito) é DESLIGADO em todos os braços
                # científicos: se a ontologia não produzir efeito, o resultado é semantic_effect = 0, nunca uma árvore Original disfarçada.
                kw = dict(common, alpha=cfg.alpha * spec.lam, beta=cfg.beta * spec.lam, error_focused_refinement=bool(spec.error_focus),
                          semantic_gain_strength=float(spec.lam), semantic_group_strength=0.15 * float(spec.lam),
                          semantic_active_query_fraction=0.65 if spec.active_queries else 0.0,
                          mirror_when_no_semantic_effect=False)
                if spec.calibration is not None:
                    kw.update(semantic_calibration=spec.calibration, semantic_lambda_cap=float(spec.lambda_cap))
                if spec.b2c:
                    kw.update(statistical_fallback=True)
                if spec.coherent:
                    kw.update(coherent_sampling=True)
                if spec.log_candidates or spec.calibration is not None:
                    kw.update(log_split_candidates=True)
                fit_kw: Dict[str, Any] = {}
                if spec.lam > 0 and spec.semantic != "none":
                    sl = ctx.orig_idx if not use_enr else list(range(ctx.n_features))
                    fit_kw.update(semantic_feature_weights=np.asarray(ctx.weights)[sl],
                                  semantic_feature_groups=[ctx.groups[i] for i in sl],
                                  semantic_relatedness_matrix=np.asarray(ctx.relatedness)[np.ix_(sl, sl)],
                                  semantic_feature_depths=np.asarray(ctx.depths)[sl])
                if use_enr:
                    fit_kw["query_projector"] = ctx.query_projector()
                    if spec.coherent:
                        fit_kw["coherent_original_indices"] = list(ctx.orig_idx)
                tree = TrepanReloadedClassifier(**kw).fit(X_fit, oracle=oracle, feature_names=names, **fit_kw)
        row["tree_training_time"] = time.perf_counter() - t0
        X_eval = _enriched(ctx, Xte, "test") if use_enr else Xte
        if bool(getattr(tree, "semantic_effect_mirror_applied_", False)):
            raise RuntimeError("Espelhamento aplicado num braço científico: o benchmark não pode substituir o Reloaded por um Original.")
        pred = np.asarray(tree.predict(X_eval))
        row.update(evaluate_model(y_real=yte, prediction=pred, labels=labels, minority_label=minority, oracle=info,
                                  oracle_prediction=oracle_preds[key]))
        row.update(oracle_name=info.name, oracle_type=info.type, oracle_feature_space=info.feature_space,
                   oracle_version=info.version, oracle_accuracy_real_labels=info.accuracy_real_labels,
                   feature_space="enriched" if use_enr else "original", uses_oracle=True, uses_real_labels_for_training=False,
                   oracle_id=frozen.oracle_id, oracle_queries=int(frozen.calls.get(spec.arm_id, {}).get("queries", 0)),
                   oracle_scope="shared_frozen_oracle" if key == "mlp_original" else "ontological_oracle_separate")
        cx = trepan_complexity(tree)
        # SÓ splits presentes na árvore FINAL (a auditoria cobre a árvore bruta, incluindo subárvores podadas)
        final_internal = {n.node_id for n in tree.iter_nodes() if not n.is_leaf}
        mirrored = bool(getattr(tree, "semantic_effect_mirror_applied_", False))
        audit_rows = [r for r in getattr(tree, "semantic_split_audit_", []) if r.get("node_id") in final_internal] if not mirrored else []
        sem_splits = sum(1 for r in audit_rows if r.get("ontology_influenced") or abs(r.get("semantic_bonus", 0.0)) > 1e-12)
        row["semantic_decision_changed_count"] = sum(1 for r in audit_rows if r.get("decision_changed"))
        row.update(self._complexity(cx, sem_splits))
        X_train_eval = _enriched(ctx, Xtr, "train") if use_enr else Xtr
        row["fidelity_train"] = float(np.mean(np.asarray(tree.predict(X_train_eval)) == oracle_train_pred))
        stc = trepan_structure(tree, names, np.std(X_fit, axis=0))
        row.update(structure_columns(stc))
        if structural is not None:
            row.update(structural_tuning_ontology_blind=bool(structural["structural_tuning_ontology_blind"]),
                       structural_source=structural.get("source"), structural_tuning_status=structural.get("tuning_status"),
                       structural_oof_fidelity=structural.get("oof_fidelity_mean"))
        gate = ontology_gate_fields(
            arm_uses_ontology=bool(spec.family == "trepan_reloaded" and spec.semantic not in ("none", "conventional")), control=bool(spec.control), ctx=ctx_real,
            structure=stc, tree=tree, final_audit_rows=audit_rows, semantic_split_count=sem_splits, mirror_applied=False)
        row.update(gate)
        uses_onto = bool(spec.family == "trepan_reloaded" and spec.semantic not in ("none", "conventional"))
        row["ontology_hash"] = (ctx_real.info.get("ontology_hash") or self._ontology_hash) if uses_onto else "none"
        row["ontology_structure_signature"] = (ctx_shuf if spec.semantic == "shuffled" else ctx_real).structure_signature() if uses_onto else "none"
        row["ontology_category"] = ontology_category(gate) if uses_onto else None
        if spec.semantic == "shuffled":
            nc = ctx_shuf.info
            row.update(shuffle_seed=nc.get("shuffle_seed"), original_ontology_hash=nc.get("original_ontology_hash"),
                       shuffled_ontology_hash=nc.get("shuffled_ontology_hash"),
                       shuffle_counts_before=json.dumps(nc.get("counts_before")), shuffle_counts_after=json.dumps(nc.get("counts_after")))
        row["non_semantic_mechanisms"] = json.dumps({
            "error_focused_refinement": bool(getattr(tree, "error_focused_refinement", False)),
            "semantic_active_query_fraction": float(getattr(tree, "semantic_active_query_fraction", 0.0)),
            "gain_criterion": getattr(tree, "gain_criterion", None)}) if spec.family == "trepan_reloaded" else None
        row.update(membership_queries=int(tree.membership_queries_), query_budget=int(tree.max_queries),
                   query_budget_exhausted=bool(getattr(tree, "query_budget_exhausted_", False)),
                   query_time=float(getattr(tree, "query_time_", 0.0)),
                   semantic_mirror_applied=False, mirror_applied=False,
                   benchmark_group=spec.group, arm_role=spec.role,
                   lambda_semantic=float(spec.lam), tree_max_n=int(common["max_n"]))
        if spec.calibration is not None or spec.log_candidates:
            summ = tree.candidate_log_summary()
            row.update(b1_calibration=spec.calibration, b1_lambda_cap=float(spec.lambda_cap), b1_candidates_logged=summ["candidates_logged"],
                       b1_nodes_with_candidates=summ["nodes_with_candidates"], b1_switch_rate=summ["switch_rate"],
                       b1_regret_median=summ["regret_median"], b1_regret_max=summ["regret_max"],
                       b1_ratio_m_over_s_median=summ["ratio_m_over_s_median"])
        if spec.family == "trepan_reloaded":
            cs = getattr(tree, "coherent_sampling_audit_", None) or {}
            row.update(coherent_sampling=bool(spec.coherent), coherent_batches=int(cs.get("batches", 0)), coherent_rows=int(cs.get("rows", 0)),
                       semantic_active_queries_selected=int(getattr(tree, "semantic_active_query_selected_", 0)))
        if spec.b2c:
            b2c_rows = list(getattr(tree, "b2c_audit_", []) or [])
            row.update(b2c_nodes=len(b2c_rows), b2c_accepted=sum(bool(r["accepted"]) for r in b2c_rows),
                       b2c_fallback_used=sum(bool(r["fallback_used"]) for r in b2c_rows),
                       b2c_conditions_met=sum(r["context_class"] == "original_reproduction_conditions_met" for r in b2c_rows),
                       b2c_diverged=sum(r["context_class"] == "context_diverged_not_reproducible" for r in b2c_rows),
                       b2c_semantic_queries=int(getattr(tree, "semantic_membership_queries_", 0)))
        acc = getattr(tree, "oracle_accounting_", None)
        if acc:
            row.update(ontology_state=acc["ontology_state"], eq_contract_version=acc["eq_contract_version"],
                       original_oracle_calls=acc["original_oracle_calls"], original_oracle_samples=acc["original_oracle_samples"],
                       semantic_oracle_calls=acc["semantic_oracle_calls"], semantic_oracle_samples=acc["semantic_oracle_samples"],
                       reused_oracle_calls=acc["reused_oracle_calls"], total_oracle_calls=acc["total_oracle_calls"],
                       total_oracle_samples=acc["total_oracle_samples"], semantic_attempt_executed=acc["semantic_attempt_executed"],
                       semantic_effect_observed=acc["semantic_effect_observed"], semantic_attempt_status=acc["semantic_attempt_status"])
        if spec.semantic != "none":
            row["semantic_processing_time"], row["reasoner_time"] = ctx.semantic_time, ctx.reasoner_time
        return row, pred

    @staticmethod
    def _complexity(cx: Dict[str, Any], semantic_splits: int) -> Dict[str, Any]:
        return dict(node_count=cx["node_count"], internal_nodes=cx["internal_node_count"], leaf_count=cx["leaf_count"],
                    depth=cx["depth"], average_leaf_depth=cx["average_leaf_depth"], average_rule_length=cx["average_rule_length"],
                    features_used=cx["n_features_used"], m_of_n_count=cx["m_of_n_count"], semantic_split_count=int(semantic_splits))
