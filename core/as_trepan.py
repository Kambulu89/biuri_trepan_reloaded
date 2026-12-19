"""AS-TREPAN v3.4.2 — lógica testada da ablação v3.4 (braços, porta D1, folhas lineares MDL) num módulo do NÚCLEO.

Extraída sem alterações de ``validation/benchmark/run_v34.py`` (que passa a importar daqui), para que a GUI possa expor EXATAMENTE o algoritmo
avaliado na campanha DEV v3.4.2 sem depender de ``validation/`` (regra ``core → validation`` proibida).
Pré-registo: ``docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md`` + ``EMENDA_V34_1.md`` + ``EMENDA_V34_2.md``.

Braços (η₀ = 1,0 e n₀ = S_min no ganho híbrido; sem fronteira — D2):
  base A/B/C/E inalterados (MLP, C4.5, TREPAN Original canónico, Reloaded v2);
  ``o_soft``       Original + ganho híbrido;
  ``o_soft_ll``    ``o_soft`` + folhas lineares esparsas sob MDL (v3.4-b; NÃO ontológico ⇒ também do lado do Original);
  ``r``            R_soft (OWL real) + P3 + porta D1 contra ``o_soft``;
  ``r_cm``         ``r`` + m-of-n conceituais com polaridade alinhada e limiares por irmão (E3);
  ``r_cm_perm``    o mesmo com a ontologia PERMUTADA (controlo negativo);
  ``r_cm_rand``    o mesmo com GRUPOS ALEATÓRIOS só no m-of-n conceitual (controlo);
  ``as_trepan``    ``r_cm`` + folhas lineares (E4: poda MDL nunca para constante); alternativa da porta = ``o_soft_ll``.

P3: ``z(O, D) ≥ 2`` só no treino. Porta D1: K = 5 dobras internas (só treino); Δacc nas linhas reais de validação, Δfid numa amostra do oráculo
sorteada SÓ da dobra de ajuste; aceita sse ``média(Δ) − t(0,95;4)·EP > 0`` (exato). O teste externo nunca entra na porta.

Também aqui (só para a GUI; nunca usados pela campanha): ``as_trepan_config`` (a MESMA configuração única do executor) e ``run_as_trepan``
(braços MLP, C4.5, Original, O_soft, O_soft+LL e AS-TREPAN sobre um dataset e uma ontologia quaisquer, com seletor do oráculo).
Dataset-agnóstico: nenhuma decisão depende da identidade, dimensão ou nº de classes do dataset.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import core.benchmark.runner as RB
from core.benchmark.runner import ArmSpec, BenchmarkConfig, BenchmarkRunner, default_arms
from core.sparse_leaf_mdl import SparseLeafMDL
from core.v34_options import (FIDSAMPLE_FACTOR, GATE_K, Z_MIN, alignment_eligibility, fidelity_sample, fold_record_d1, gate_folds,
                              lcb_decision, public_folds, random_groups)

# ---- constantes do pré-registo v3.4
ETA0 = 1.0
LAMBDA_CAP = 0.40
SCHEDULE = "depth_decay"
GAMMA = 0.7
BASE_GROUPS = ("A", "B", "C", "E")

SOFT = {"hybrid_gain_eta0": ETA0, "hybrid_gain_n0": None}
R_SOFT = dict(SOFT, semantic_lambda_schedule=SCHEDULE, semantic_lambda_gamma=GAMMA)
CM = {"conceptual_mofn": True, "conceptual_mofn_rule": "aligned", "conceptual_mofn_thresholds": "per_sibling"}
VERSION = "v3.4.3"
IMBALANCE_THRESHOLD = 3.0              # E5 (EMENDA_V34_3): o mesmo limiar global do Oracle factory_balanced (core/mlp_balanced)
LL_KW = {"min_real_rows_floor": 30, "min_real_rows_per_class": 10, "prune_to_constant": False,
         "disable_linear_if_imbalance": IMBALANCE_THRESHOLD}


def make_sparse_leaf() -> SparseLeafMDL:
    return SparseLeafMDL(**LL_KW)


def v34_arms(cfg) -> Tuple[List[ArmSpec], Dict[str, Dict[str, object]], Dict[str, str]]:
    """(braços, parâmetros extra por braço, braço Reloaded → braço alternativo da porta)."""
    base = {a.group: a for a in default_arms(cfg) if a.group in BASE_GROUPS + ("F",)}
    arms = [base[g] for g in BASE_GROUPS]
    extra: Dict[str, Dict[str, object]] = {}
    fallback: Dict[str, str] = {}

    def o_arm(a_id, params, what):
        arms.append(dataclasses.replace(base["C"], arm_id=a_id, group="", role="v34_original_equivalent", description=what))
        extra[a_id] = params

    o_arm("o_soft", dict(SOFT), "v3.4 O_soft: Original + ganho híbrido (η₀=1, n₀=S_min)")
    o_arm("o_soft_ll", dict(SOFT, _ll=True), "v3.4 O_soft + folhas lineares esparsas sob MDL (alvo = predict_proba do oráculo)")

    def r_arm(a_id, src, params, fb, what):
        arms.append(dataclasses.replace(base[src], arm_id=a_id, group="", role="v34_reloaded", calibration="bounded", lambda_cap=LAMBDA_CAP,
                                        description=f"v3.4 {what}; P3 z≥{Z_MIN:g}, porta D1 K={GATE_K} LCB contra {fb}"))
        extra[a_id] = params
        fallback[a_id] = fb

    r_arm("r", "E", dict(R_SOFT), "o_soft", "R_soft (OWL real)")
    r_arm("r_cm", "E", dict(R_SOFT, **CM), "o_soft", "R_soft + m-of-n conceituais com polaridade (OWL real)")
    r_arm("r_cm_perm", "F", dict(R_SOFT, **CM), "o_soft", "R_soft + m-of-n conceituais, OWL PERMUTADA (controlo)")
    r_arm("r_cm_rand", "E", dict(R_SOFT, **CM, _random_groups=True), "o_soft", "R_soft + m-of-n conceituais com GRUPOS ALEATÓRIOS (controlo)")
    r_arm("as_trepan", "E", dict(R_SOFT, **CM, _ll=True), "o_soft_ll", "AS-TREPAN: R_soft + m-of-n conceituais + folhas lineares MDL")
    return arms, extra, fallback


_LAST_TREE: List[object] = [None]


@contextlib.contextmanager
def _patched_trees(ll: bool):
    """Regista a última árvore ajustada; com ``ll`` acrescenta o invólucro v3.4-b (pós-ajuste, dentro do âmbito do oráculo do braço)."""
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier

    def spy(cls):
        class Spy(cls):
            def fit(self, X, *a, oracle=None, **k):
                out = super().fit(X, *a, oracle=oracle, **k)
                if ll:
                    self.sparse_leaf_ = make_sparse_leaf().fit(self, oracle)
                _LAST_TREE[0] = self
                return out

            def predict(self, X):
                sl = self.__dict__.get("sparse_leaf_")
                return sl.predict(X) if sl is not None else super().predict(X)
        Spy.__name__, Spy.__qualname__ = cls.__name__, cls.__qualname__
        return Spy

    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = spy(orig_o), spy(orig_r)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r


class V34Runner(BenchmarkRunner):
    def __init__(self, config, arms=None, verbose: bool = False):
        arm_list, self.v34_extra, self.v34_fallback = v34_arms(config)
        self._specs = {a.arm_id: a for a in arm_list}
        super().__init__(config, arms or arm_list, verbose)

    def _params(self, arm_id: str, ctx) -> Tuple[Dict[str, object], bool]:
        p = dict(self.v34_extra.get(arm_id, {}))
        ll = bool(p.pop("_ll", False))
        if p.pop("_random_groups", False):
            p["conceptual_mofn_groups"] = random_groups(list(ctx.groups), self._unit_seed)
        return p, ll

    def _fit_eval_as(self, spec, params_from: str, args, kwargs, ctx=None):
        args = list(args)
        ctx = ctx if ctx is not None else (args[11] if self._specs[params_from].semantic == "shuffled" else args[10])
        params, ll = self._params(params_from, ctx)
        args[15] = dict(args[15], **params)
        _LAST_TREE[0] = None
        with _patched_trees(ll):
            row, pred = BenchmarkRunner._run_arm(self, spec, *args, **kwargs)
        tree = _LAST_TREE[0]
        if tree is not None:
            sl = tree.__dict__.get("sparse_leaf_")
            if sl is not None:
                a = sl.audit_
                row.update(ll_applied=True, ll_node_count=a["ll_node_count"], ll_depth=a["ll_depth"], ll_leaves=a["ll_leaves"],
                           ll_linear_leaves=a["ll_linear_leaves"], ll_linear_params=a["ll_linear_params"], ll_nodes_pruned=a["nodes_pruned"],
                           ll_pool_rows=a["pool_rows"], ll_oracle_logical_rows=a["oracle_cache"]["logical_rows"],
                           ll_oracle_physical_rows=a["oracle_cache"]["physical_rows"], ll_real_rows=a["real_rows"],
                           ll_min_real_rows=a["min_real_rows"], ll_linear_blocked_by_support=a["linear_blocked_by_support"],
                           ll_constant_prunes_blocked=a.get("constant_prunes_blocked", 0),
                           ll_imbalance_ratio_oracle_train=a.get("imbalance_ratio_oracle_train"),
                           ll_linear_disabled_by_imbalance=a.get("linear_disabled_by_imbalance"))
            cm = getattr(tree, "conceptual_mofn_audit_", None)
            if cm is not None:
                row["v34_conceptual_mofn_audit"] = json.dumps(cm)
        return row, pred

    def _fields(self, arm_id: str) -> Dict[str, object]:
        p = self.v34_extra.get(arm_id, {})
        return dict(v34_hybrid_gain_eta0=float(p.get("hybrid_gain_eta0", 0.0)), v34_hybrid_gain_n0="S_min" if "hybrid_gain_eta0" in p else None,
                    v34_conceptual_mofn=bool(p.get("conceptual_mofn", False)), v34_random_groups=bool(p.get("_random_groups", False)),
                    v34_sparse_leaves=bool(p.get("_ll", False)), v34_lambda_schedule=p.get("semantic_lambda_schedule"),
                    v34_version=VERSION, v34_conceptual_mofn_rule=p.get("conceptual_mofn_rule"),
                    v34_conceptual_mofn_thresholds=p.get("conceptual_mofn_thresholds"))

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        self._unit_seed = int(seed)
        args = [ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                oracle_preds, infos, selected, budget, seed, labels, minority]
        kw = dict(fo=fo, fe=fe, oracle_train_pred=oracle_train_pred, structural=structural)
        if spec.arm_id not in self.v34_fallback:
            row, pred = self._fit_eval_as(spec, spec.arm_id, args, kw) if spec.arm_id in self.v34_extra else \
                BenchmarkRunner._run_arm(self, spec, *args, **kw)
            row.update(self._fields(spec.arm_id))
            return row, pred
        fb_id = self.v34_fallback[spec.arm_id]
        ctx = ctx_shuf if spec.semantic == "shuffled" else ctx_real
        t0 = time.perf_counter()
        elig = alignment_eligibility(np.asarray(Xtr, dtype=float), [ctx.groups[i] for i in ctx.orig_idx], seed=int(seed))
        gate = self._gate(spec, fb_id, args, kw, Xtr, ytr, fo, seed) if elig["eligible"] else None
        gate_seconds = time.perf_counter() - t0
        use_reloaded = bool(elig["eligible"] and gate["decision"]["accept_reloaded"])
        if use_reloaded:
            row, pred = self._fit_eval_as(spec, spec.arm_id, args, kw)
        else:
            # Original equivalente (S2): o braço alternativo ajustado no treino completo, contabilizado no âmbito deste braço
            row, pred = self._fit_eval_as(dataclasses.replace(self._specs[fb_id], arm_id=spec.arm_id), fb_id, args, kw)
            row["arm"] = spec.arm_id
        row.update(self._fields(spec.arm_id))
        dec = gate["decision"] if gate else {}
        row.update(v34_z=elig["z"], v34_alignment_A=elig["A"], v34_alignment_status=elig["status"], v34_eligible=elig["eligible"],
                   v34_fallback_arm=fb_id, v34_gate_k=(GATE_K if gate else None), v34_gate_fidsample_factor=(FIDSAMPLE_FACTOR if gate else None),
                   v34_gate_stratified=(gate["stratified"] if gate else None),
                   v34_gate_folds=(json.dumps(gate["folds"]) if gate else None),
                   v34_gate_mean_delta=dec.get("mean_delta"), v34_gate_mean_delta_acc=dec.get("mean_delta_acc"),
                   v34_gate_mean_delta_fid=dec.get("mean_delta_fid"), v34_gate_se=dec.get("se_delta"),
                   v34_gate_t=dec.get("t_critical"), v34_gate_lcb=dec.get("lcb"),
                   v34_gate_accept=(dec.get("accept_reloaded") if gate else None),
                   v34_gate_oracle_queries=(gate["oracle_queries"] if gate else 0), v34_gate_seconds=gate_seconds,
                   v34_decision=("reloaded" if use_reloaded else ("fallback_gate" if elig["eligible"] else "fallback_ineligible")),
                   v34_output_is_reloaded=use_reloaded)
        return row, pred

    def _gate(self, spec, fb_id, args, kw, Xtr, ytr, fo, seed) -> Dict[str, object]:
        folds, stratified = gate_folds(np.asarray(ytr), GATE_K, int(seed))
        recs = []
        before = {k: int(v["queries"]) for k, v in fo.calls.items()}
        fb_spec = self._specs[fb_id]
        for k, (tr, va) in enumerate(folds):
            Xf, yf, Xv, yv = Xtr[tr], ytr[tr], Xtr[va], ytr[va]
            S = fidelity_sample(Xf, len(va), int(seed), k)                     # SÓ da dobra de ajuste (D1)
            with fo.scope(f"gate::{spec.arm_id}::fidsample::k{k}"):
                oracle_s = np.asarray(fo.predict(S))
            with fo.scope(f"gate::{spec.arm_id}::val::k{k}"):
                ref_v = np.asarray(fo.predict(Xv))
            with fo.scope(f"gate::{spec.arm_id}::fit_ref::k{k}"):
                ref_f = np.asarray(fo.predict(Xf))
            Xe = np.vstack([Xv, S])
            ye = np.concatenate([np.asarray(yv), oracle_s.astype(np.asarray(yv).dtype, copy=False)])
            fa = list(args)
            fa[1:5] = [Xf, yf, Xe, ye]
            fa[12] = {"mlp_original": np.concatenate([ref_v, oracle_s])}
            fkw = dict(kw, oracle_train_pred=ref_f)
            _, pc = self._fit_eval_as(dataclasses.replace(spec, arm_id=f"gate::{spec.arm_id}::k{k}"), spec.arm_id, fa, fkw)
            _, pf = self._fit_eval_as(dataclasses.replace(fb_spec, arm_id=f"gate::{spec.arm_id}::fallback::k{k}"), fb_id, fa, fkw)
            n = len(va)
            recs.append(fold_record_d1(k, yv, pc[:n], pf[:n], oracle_s, pc[n:], pf[n:], n_fit=len(tr)))
        queries = sum(int(v["queries"]) - before.get(name, 0) for name, v in fo.calls.items() if name.startswith(f"gate::{spec.arm_id}::"))
        return {"stratified": stratified, "folds": public_folds(recs), "decision": lcb_decision(recs), "oracle_queries": int(queries)}



# ====================================================================================================== uso pela GUI (fora da campanha)
EVALUATION_SCHEME = "holdout"          # = manifesto de avaliação da campanha (validation/benchmark/manifest.EVALUATION)
EVALUATION_TEST_SIZE = 0.25
GUI_ARM_IDS = ("mlp_original", "c45", "trepan_original", "o_soft_ll", "as_trepan")

ORACLE_FACTORY = "factory"
ORACLE_FACTORY_BALANCED = "factory_balanced"
ORACLE_OPTIMIZED = "optimized"
ORACLE_FACTORY_BALANCED_CALIBRATED = "factory_balanced_calibrated"   # O1 (PREREGISTO_ORACULO_CALIBRADO.md)
ORACLE_OPTIMIZED_ACC = "optimized_acc"                               # O2 (PREREGISTO_ORACULO_CALIBRADO.md)
ORACLE_CHOICES = (ORACLE_FACTORY, ORACLE_FACTORY_BALANCED, ORACLE_OPTIMIZED, ORACLE_FACTORY_BALANCED_CALIBRATED, ORACLE_OPTIMIZED_ACC)
OPTIMIZED_MLP_TRIALS = 12              # toda a grelha de ``core.benchmark.runner.fit_mlp`` (pesquisa por CV interna, só treino)


def as_trepan_config(seed: int) -> BenchmarkConfig:
    """A MESMA configuração única usada pelo executor da campanha (sem hiperparâmetros por dataset; estrutura pelo tuning congelado)."""
    return BenchmarkConfig(seeds=(int(seed),), scheme=EVALUATION_SCHEME, test_size=EVALUATION_TEST_SIZE, extra_ablations=False,
                           different_oracle_experiment=False, structure_tuning=True, n_boot=10000)


@contextlib.contextmanager
def oracle_builder(kind: str):
    """Seletor do oráculo (o MESMO MLP é congelado e consultado por TODOS os braços — nunca só pelo Reloaded).

    ``factory``           MLP de referência (``fit_mlp`` sem pesquisa) — exatamente o oráculo da campanha;
    ``factory_balanced``  o mesmo MLP treinado com sobre-amostragem do treino até à maioritária quando o desequilíbrio do TREINO ≥ 3
                          (``core.mlp_balanced``; abaixo do limiar = ``factory``);
    ``optimized``         MLP escolhido por pesquisa na grelha de ``fit_mlp`` com CV interna (balanced accuracy, só treino);
    ``factory_balanced_calibrated``  O1: = ``factory`` abaixo do limiar; acima, perfil pelo n original + sobre-amostragem + correção de prior;
    ``optimized_acc``     O2: grelha pré-registada (``lbfgs`` incluído, ``alpha`` até 1) selecionada pela ACCURACY em CV interna (só treino).
    O1/O2: ``core/mlp_calibrated.py``, pré-registo ``docs/v3_nextgen/PREREGISTO_ORACULO_CALIBRADO.md``.
    """
    if kind not in ORACLE_CHOICES:
        raise ValueError(f"oráculo desconhecido: {kind!r} (opções: {ORACLE_CHOICES})")
    if kind in (ORACLE_FACTORY_BALANCED_CALIBRATED, ORACLE_OPTIMIZED_ACC):
        from core.mlp_calibrated import fit_mlp_balanced_calibrated, fit_mlp_optimized_acc
        original = RB.fit_mlp
        RB.fit_mlp = fit_mlp_balanced_calibrated if kind == ORACLE_FACTORY_BALANCED_CALIBRATED else fit_mlp_optimized_acc
        try:
            yield
        finally:
            RB.fit_mlp = original
        return
    if kind != ORACLE_FACTORY_BALANCED:
        yield
        return
    from core.mlp_balanced import balanced_resample
    original = RB.fit_mlp

    def balanced_fit_mlp(X, y, seed, trials=0, inner_splits=3):
        Xb, yb, audit = balanced_resample(X, y, seed=int(seed))
        model, info = original(Xb, yb, seed, trials, inner_splits)
        info = dict(info, oracle_builder=ORACLE_FACTORY_BALANCED, resampling=audit)
        return model, info

    RB.fit_mlp = balanced_fit_mlp
    try:
        yield
    finally:
        RB.fit_mlp = original


def dataset_from_table(X, y, feature_names, name: str = "dataset", *, declared_types=None, dictionary=None):
    """``(Dataset, nomes das classes, auditoria EC11 ou None)`` a partir das matrizes carregadas na GUI.

    Features numéricas e finitas sem ``dictionary``: caminho direto, idêntico ao do benchmark (sem codificação). Caso contrário (texto/categorias,
    valores em falta, ou dicionário explícito): codificação EC11 por dicionário (``core/ec11_encoding.py``) — o dicionário dado, ou o
    declarado no ARFF (``declared_types``), ou, em último caso, inferido dos níveis observados (exploratório; fica registado na auditoria)."""
    import pandas as pd
    from core.benchmark.runner import Dataset
    from core.ec11_encoding import dictionary_from_frame, encode
    names = [str(n) for n in feature_names]
    X_obj = np.asarray(X, dtype=object)
    if X_obj.ndim != 2 or X_obj.shape[1] != len(names) or len(X_obj) != len(y):
        raise ValueError("Dados inconsistentes: X, y e nomes das features não têm dimensões compatíveis.")
    y_arr = np.asarray(y, dtype=object)
    y_missing = np.array([v is None or (isinstance(v, float) and not np.isfinite(v)) for v in y_arr])
    if y_missing.any():
        raise ValueError("O alvo tem valores em falta: retire essas linhas antes (o alvo nunca é imputado).")
    labels, codes = np.unique(y_arr.astype(str), return_inverse=True)
    if len(labels) < 2:
        raise ValueError("O alvo precisa de pelo menos duas classes.")
    class_names = [str(v) for v in labels]
    if dictionary is None:
        try:
            Xf = np.asarray(X, dtype=float)
            numeric_clean = bool(np.isfinite(Xf).all())
        except (TypeError, ValueError):
            numeric_clean = False
        if numeric_clean:
            return Dataset(str(name), Xf, codes, names, list(range(len(labels)))), class_names, None
    frame = pd.DataFrame(X_obj, columns=names)
    if dictionary is None:
        dictionary = dictionary_from_frame(frame, target="__alvo__", declared_types=declared_types)
    enc = encode(frame, dictionary)
    info = {**enc.audit, "encoded_feature_names": list(enc.feature_names), "origins": enc.origins, "dictionary": dictionary.to_dict()}
    return Dataset(str(name), enc.X, codes, enc.feature_names, list(range(len(labels)))), class_names, info


def dataset_from_arrays(X, y, feature_names, name: str = "dataset"):
    """``(Dataset, nomes das classes)``; ver ``dataset_from_table`` (dados mistos/ausentes passam pela codificação EC11)."""
    ds, class_names, _info = dataset_from_table(X, y, feature_names, name)
    return ds, class_names


@dataclasses.dataclass
class ASTrepanOutcome:
    result: Any                                    # core.benchmark.runner.BenchmarkResult
    oracle: str
    seed: int
    frame: Any                                     # pandas.DataFrame com uma linha por braço
    class_names: List[str] = dataclasses.field(default_factory=list)
    models: Dict[str, Any] = dataclasses.field(default_factory=dict)   # braço -> modelo final avaliado (árvores para a GUI; só leitura)
    feature_names: List[str] = dataclasses.field(default_factory=list)
    encoding: Optional[Dict[str, Any]] = None       # auditoria EC11 quando os dados foram codificados por dicionário (None = numéricos diretos)

    def metrics(self) -> Dict[str, Dict[str, Any]]:
        """Métricas já calculadas pelo runner (nada é recalculado): accuracy, precision/BA/macro-F1 e fidelidade, por braço."""
        out: Dict[str, Dict[str, Any]] = {}
        cols = {"accuracy": "accuracy_real_labels", "precision_macro": "precision_macro_real_labels",
                "balanced_accuracy": "balanced_accuracy_real_labels", "macro_f1": "macro_f1_real_labels",
                "recall_macro": "recall_macro_real_labels", "fidelity": "fidelity_to_oracle", "node_count": "node_count",
                "ll_node_count": "ll_node_count", "ll_linear_leaves": "ll_linear_leaves", "ll_linear_params": "ll_linear_params",
                "v34_decision": "v34_decision", "v34_z": "v34_z", "v34_gate_lcb": "v34_gate_lcb", "n_test": "n_test"}
        for _, row in self.frame.iterrows():
            rec = {}
            for k, c in cols.items():
                v = row.get(c) if c in row.index else None
                rec[k] = None if v is None or (isinstance(v, float) and not np.isfinite(v)) else (v.item() if hasattr(v, "item") else v)
            out[str(row["arm"])] = rec
        return out


class _CapturingRunner(V34Runner):
    """Igual ao ``V34Runner``; além disso guarda (só referência, nada é alterado) o modelo FINAL de cada braço — o último ajustado na sua
    execução, depois das dobras da porta — para a GUI desenhar exatamente as árvores avaliadas. Só usado por ``run_as_trepan``."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.final_models: Dict[str, Any] = {}

    def _run_arm(self, spec, *args, **kwargs):
        fitted: List[Any] = []
        originals = (RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier, RB.C45Classifier)

        def spy(cls):
            class Capture(cls):
                def fit(self, *fa, **fk):
                    out = super().fit(*fa, **fk)
                    fitted.append(self)
                    return out
            Capture.__name__, Capture.__qualname__ = cls.__name__, cls.__qualname__
            return Capture

        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier, RB.C45Classifier = (spy(c) for c in originals)
        try:
            row, pred = super()._run_arm(spec, *args, **kwargs)
        finally:
            RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier, RB.C45Classifier = originals
        if fitted:
            self.final_models[spec.arm_id] = fitted[-1]
        return row, pred


def run_as_trepan(dataset, ontology=None, *, seed: int = 42, oracle: str = ORACLE_FACTORY,
                  arms: Sequence[str] = GUI_ARM_IDS, config: Optional[BenchmarkConfig] = None) -> ASTrepanOutcome:
    """Executa o AS-TREPAN v3.4.2 (e os seus termos de comparação) sobre ``dataset`` (``core.benchmark.runner.Dataset``) e ``ontology``
    (caminho OWL, provider programático ou ``None``). Sem ontologia os braços semânticos são SALTADOS com razão explícita (``result.skipped``).
    Resultado exploratório (``observed_only``): uma partição, uma seed."""
    cfg = config if config is not None else as_trepan_config(seed)
    if oracle == ORACLE_OPTIMIZED:
        cfg = dataclasses.replace(cfg, mlp_trials=OPTIMIZED_MLP_TRIALS)
    runner = _CapturingRunner(cfg)
    wanted = set(arms)
    unknown = wanted - {a.arm_id for a in runner.arms}
    if unknown:
        raise ValueError(f"braços desconhecidos: {sorted(unknown)}")
    runner.arms = [a for a in runner.arms if a.arm_id in wanted]
    with oracle_builder(oracle):
        result = runner.run(dataset, ontology)
    return ASTrepanOutcome(result=result, oracle=oracle, seed=int(seed), frame=result.frame(), models=dict(runner.final_models),
                           feature_names=list(dataset.feature_names))


__all__ = ["ETA0", "LAMBDA_CAP", "SCHEDULE", "GAMMA", "BASE_GROUPS", "SOFT", "R_SOFT", "CM", "VERSION", "LL_KW", "make_sparse_leaf", "v34_arms",
           "V34Runner", "IMBALANCE_THRESHOLD", "FIDSAMPLE_FACTOR", "GATE_K", "Z_MIN", "alignment_eligibility", "fidelity_sample", "fold_record_d1", "gate_folds",
           "lcb_decision", "public_folds", "random_groups", "EVALUATION_SCHEME", "EVALUATION_TEST_SIZE", "GUI_ARM_IDS", "ORACLE_CHOICES",
           "ORACLE_FACTORY", "ORACLE_FACTORY_BALANCED", "ORACLE_OPTIMIZED", "ORACLE_FACTORY_BALANCED_CALIBRATED", "ORACLE_OPTIMIZED_ACC", "OPTIMIZED_MLP_TRIALS", "as_trepan_config", "oracle_builder",
           "ASTrepanOutcome", "run_as_trepan", "dataset_from_arrays", "dataset_from_table"]
