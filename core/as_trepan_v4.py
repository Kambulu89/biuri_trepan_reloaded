"""AS-TREPAN v4 — opções e ligação dos mecanismos v4 ao TREPAN (docs/v4_nextgen/PLANO_AS_TREPAN_V4.md, PR 4.1-a).

``core/as_trepan.py`` (v3.4.3) NÃO se altera. Este módulo acrescenta:

* ``AS4Options`` — dataclass congelada; TODAS as flags desligadas por omissão (``sampler = "marginal"``). Com as omissões nada é ligado:
  ``v4_patched_trees(AS4Options())`` não toca em nenhuma classe e as saídas são byte-idênticas às da ``main`` (contrato de equivalência).
* 1a (trilha AS, NÃO ontológica): ``sampler ∈ {marginal, copula, gmm}``. Ligação pelo gancho que já existe no Original
  (``_draw_membership_queries``): o modelo marginal que o TREPAN passaria ao sorteio é substituído por um ``ManifoldDistributionModel``
  ajustado às linhas reais do nó (se forem ≥ ``manifold_min_rows``) ou ao treino completo. As restantes decisões do TREPAN (modelo local,
  orçamento de consultas, fronteira, testes, paragem) ficam exatamente as do Original. A base ``O_manifold`` = Original + 1a.
* 2 (trilha AS, NÃO ontológica; PR 4.1-b): ``validation_pruning`` — poda de custo-complexidade com α escolhido numa validação interna
  (fração ``prune_val_fraction`` das linhas de treino, estratificada pelo rótulo do ORÁCULO; nunca rótulos reais) pela fidelidade ao
  oráculo; ``refine_extra_nodes`` — refinamento do erro residual: orçamento extra de nós gasto pelo best-first do Original
  (prioridade ``Reach·E``) e depois podado pela mesma validação. A árvore final cresce no treino completo e é podada com o α escolhido.

* 3 (PR 4.1-c): ``oblique ∈ {off, free, owl}`` — cortes oblíquos esparsos. ``free`` = 3a (trilha AS, NÃO ontológica); ``owl`` = 3b (trilha R,
  só dentro do mesmo conceito-pai OWL). ``core/v4/oblique_splits.py``.
* 1b (trilha R; PR 4.1-c): ``owl_projection`` — projeção das consultas que contradizem restrições AFIRMADAS na OWL. ``core/v4/owl_projection.py``.
  3b e 1b recebem a estrutura em ``V4Semantics``; sem estrutura aplicável não são ligados (S0–S2 ≡ base).

* 5a (trilha AS, NÃO ontológica; PR 4.2): ``oblique`` com ``mlp`` — suportes dentro dos conceitos descobertos no oráculo
  (``core/v4/concept_discovery.py``). ``free+owl`` e ``free+mlp`` acrescentam uma origem à procura livre, que fica igual nos dois lados.
* 4 (trilha AS; PR 4.2): ``sparse_leaf = "v2"`` — folhas lineares esparsas v2 (``core/v4/sparse_leaf_v2.py``).
* O_soft não é uma flag v4: é o ``hybrid_gain_eta0`` do Original, e os cortes oblíquos usam o mesmo critério.

Dataset-agnóstico: nenhum parâmetro depende da identidade, dimensão ou nº de classes do dataset.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Dict, Optional

import numpy as np

SAMPLERS = ("marginal", "copula", "gmm")
OBLIQUE_MODES = ("off", "free", "owl", "mlp", "free+owl", "free+mlp")
LEAF_MODES = ("off", "v2")
VERSION = "v4.2"


@dataclasses.dataclass(frozen=True)
class AS4Options:
    """Flags do AS-TREPAN v4. As omissões reproduzem exatamente o v3.4.3 / Original (nada é ligado)."""

    sampler: str = "marginal"            # 1a: "marginal" (Original), "copula" (cópula gaussiana) ou "gmm" (mistura gaussiana local)
    manifold_min_rows: int = 20          # 1a: mínimo de linhas reais no nó para ajustar a variedade local (abaixo: variedade do treino completo)
    gmm_max_components: int = 5          # 1a: teto global de componentes do GMM (escolha por BIC em 1..teto)
    validation_pruning: bool = False     # 2: poda de custo-complexidade com α escolhido em validação interna (fidelidade ao oráculo)
    prune_val_fraction: float = 0.2      # 2: fração das linhas de treino reservada à validação interna da poda
    refine_extra_nodes: int = 0          # 2: orçamento extra de nós para o refinamento do erro residual (exige validation_pruning)
    oblique: str = "off"                 # 3: origens dos suportes: "free" (3a), "owl" (3b), "mlp" (5a), "free+owl", "free+mlp"
    oblique_max_arity: int = 3           # 3: nº máximo de variáveis por corte oblíquo
    oblique_max_candidates: int = 64     # 3: teto de suportes ajustados por nó (igual em 3a, 3b e controlos)
    owl_projection: bool = False         # 1b: projeção OWL das consultas sob OWA
    owl_min_coverage: float = 0.99       # 1b: fração do treino que tem de cumprir um axioma para ele se aplicar
    sparse_leaf: str = "off"             # 4: "off" ou "v2" (folhas lineares esparsas v2)
    leaf_min_class_support: int = 5      # 4: linhas reais para uma classe contar em K_efetivo
    leaf_prior_correction: bool = True   # 4: correção de prior dos interceptos
    leaf_guard_ratio: float = 3.0        # 4: desequilíbrio a partir do qual a guarda atua

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler deve ser um de {SAMPLERS}.")
        if int(self.manifold_min_rows) < 3:
            raise ValueError("manifold_min_rows deve ser ≥ 3.")
        if int(self.gmm_max_components) < 1:
            raise ValueError("gmm_max_components deve ser ≥ 1.")
        if not (0.0 < float(self.prune_val_fraction) < 0.5):
            raise ValueError("prune_val_fraction deve estar em ]0; 0,5[.")
        if int(self.refine_extra_nodes) < 0:
            raise ValueError("refine_extra_nodes deve ser ≥ 0.")
        if int(self.refine_extra_nodes) > 0 and not self.validation_pruning:
            raise ValueError("refine_extra_nodes > 0 exige validation_pruning=True (o orçamento extra só é aceite se a validação o mantiver).")

        if self.oblique not in OBLIQUE_MODES:
            raise ValueError(f"oblique deve ser um de {OBLIQUE_MODES}.")
        if int(self.oblique_max_arity) < 2:
            raise ValueError("oblique_max_arity deve ser ≥ 2.")
        if int(self.oblique_max_candidates) < 1:
            raise ValueError("oblique_max_candidates deve ser ≥ 1.")
        if not (0.0 < float(self.owl_min_coverage) <= 1.0):
            raise ValueError("owl_min_coverage deve estar em ]0; 1].")
        if self.sparse_leaf not in LEAF_MODES:
            raise ValueError(f"sparse_leaf deve ser um de {LEAF_MODES}.")
        if int(self.leaf_min_class_support) < 1 or not float(self.leaf_guard_ratio) >= 1.0:
            raise ValueError("leaf_min_class_support e leaf_guard_ratio devem ser ≥ 1.")

    @property
    def is_default(self) -> bool:
        return self == AS4Options()

    def to_dict(self) -> Dict[str, object]:
        return dict(dataclasses.asdict(self), version=VERSION)


def _node_seed(random_state: int, node_id: int) -> int:
    return int(np.random.SeedSequence([int(random_state) & 0xFFFFFFFF, max(0, int(node_id)) + 1, 0x1A]).generate_state(1)[0])


class ManifoldSamplingMixin:
    """Substitui, no gancho ``_draw_membership_queries``, o modelo marginal do Original pelo modelo de variedade (1a)."""

    _v4_options: AS4Options = AS4Options()

    def fit(self, X, *args, **kwargs):
        self._v4_fit_X = np.asarray(X, dtype=float)
        self._v4_models = {}
        self.v4_sampler_audit_ = {"sampler": self._v4_options.sampler, "nodes_local": 0, "nodes_global": 0, "passthrough_calls": 0,
                                  "rows_requested": 0, "candidates_drawn": 0, "candidates_rejected": 0, "marginal_fallback_rows": 0}
        return super().fit(X, *args, **kwargs)

    def _v4_model_for(self, node):
        from core.v4.manifold_sampler import ManifoldDistributionModel
        opts = self._v4_options
        real = np.asarray(node.real_X, dtype=float)
        local = len(real) >= int(opts.manifold_min_rows)
        key = int(node.node_id) if local else -1
        model = self._v4_models.get(key)
        if model is None:
            model = ManifoldDistributionModel(opts.sampler, random_state=_node_seed(self.random_state, key + 1),
                                              gmm_max_components=opts.gmm_max_components).fit(real if local else self._v4_fit_X)
            self._v4_models[key] = model
            self.v4_sampler_audit_["nodes_local" if local else "nodes_global"] += 1
        return model

    def _draw_membership_queries(self, model, n, constraints, node):
        from core.trepan_original import FeatureDistributionModel
        a = self.v4_sampler_audit_
        if type(model) is not FeatureDistributionModel or n <= 0:
            a["passthrough_calls"] += 1                              # modelos especiais do Reloaded (p. ex. espaço coerente): intocados
            return super()._draw_membership_queries(model, n, constraints, node)
        m = self._v4_model_for(node)
        before = (getattr(m, "n_drawn_", 0), getattr(m, "n_rejected_", 0), getattr(m, "n_marginal_fallback_", 0))
        out = super()._draw_membership_queries(m, n, constraints, node)
        a["rows_requested"] += int(n)
        a["candidates_drawn"] += int(getattr(m, "n_drawn_", 0) - before[0])
        a["candidates_rejected"] += int(getattr(m, "n_rejected_", 0) - before[1])
        a["marginal_fallback_rows"] += int(getattr(m, "n_marginal_fallback_", 0) - before[2])
        return out


class ValidationPruningMixin:
    """2: cresce em (1 − f) das linhas, escolhe α na validação (fidelidade ao oráculo), recresce no treino completo e poda com esse α."""

    _v4_options: AS4Options = AS4Options()

    def fit(self, X, y=None, *, oracle=None, **kwargs):
        from sklearn.model_selection import train_test_split
        from core.v4.validation_pruning import choose_alpha, prune_at_alpha
        opts = self._v4_options
        X = np.asarray(X, dtype=float)
        if oracle is None:
            raise ValueError("validation_pruning exige o oráculo (a validação mede fidelidade ao oráculo, nunca rótulos reais).")
        y_or = np.asarray(oracle.predict(X))
        idx = np.arange(len(X))
        rs = int(np.random.SeedSequence([int(self.random_state) & 0xFFFFFFFF, 0x41B]).generate_state(1)[0])
        try:
            fit_i, val_i = train_test_split(idx, test_size=float(opts.prune_val_fraction), stratify=y_or, random_state=rs)
        except ValueError:
            fit_i, val_i = train_test_split(idx, test_size=float(opts.prune_val_fraction), random_state=rs)
        fit_i, val_i = np.sort(fit_i), np.sort(val_i)
        base_nodes, base_queries = int(self.max_nodes), int(self.max_queries)
        extra = int(opts.refine_extra_nodes)
        try:
            if extra:
                self.max_nodes = base_nodes + extra                                   # orçamento do refinamento (o mesmo best-first)
                self.max_queries = int(round(base_queries * (base_nodes + extra) / max(1, base_nodes)))
            super().fit(X[fit_i], y=None if y is None else np.asarray(y)[fit_i], oracle=oracle, **kwargs)
            q_cal = int(self.membership_queries_)
            sel = choose_alpha(self, X[val_i], y_or[val_i])
            nodes_cal = int(self._count_nodes(self.root_))
            super().fit(X, y=y, oracle=oracle, **kwargs)
            q_final = int(self.membership_queries_)
            res = prune_at_alpha(self, sel["alpha"])
        finally:
            self.max_nodes, self.max_queries = base_nodes, base_queries
        self.node_count_ = int(self._count_nodes(self.root_))
        self.v4_pruning_audit_ = {"alpha": sel["alpha"], "n_alphas": len(sel["sequence_alphas"]), "val_rows": int(len(val_i)),
                                  "fit_rows_calibration": int(len(fit_i)), "refine_extra_nodes": extra,
                                  "calibration_tree_nodes": nodes_cal, "val_fidelity_unpruned": sel["val_fidelity_unpruned"],
                                  "val_fidelity_chosen": sel["val_fidelity_chosen"], "nodes_before": res["nodes_before"],
                                  "nodes_after": res["nodes_after"], "calibration_membership_queries": q_cal,
                                  "final_membership_queries": q_final, "oracle_label_rows_validation": int(len(val_i)),
                                  "uses_real_labels": False, "uses_test_data": False}
        return self


_SUBCLASS_CACHE: Dict[tuple, type] = {}


def v4_tree_class(cls: type, opts: AS4Options, semantics=None) -> type:
    """Classe TREPAN com os mecanismos v4 ligados; com as omissões devolve a PRÓPRIA ``cls`` (identidade).

    ``semantics`` (``core.v4.semantics.V4Semantics``) só é usada por 3b e 1b. Sem grupos ou sem restrições, o mecanismo respetivo não entra."""
    from core.v4.oblique_splits import ObliqueSplitMixin
    from core.v4.owl_projection import OwlProjectionMixin
    from core.v4.sparse_leaf_v2 import SparseLeafV2Mixin
    origins = opts.oblique.split("+")
    groups = tuple(g for g in semantics.groups if len(g) >= 2) if (semantics is not None and "owl" in origins) else ()
    if "owl" in origins and not groups and len(origins) > 1:            # S0–S2: sem estrutura OWL fica exatamente a procura livre
        opts = dataclasses.replace(opts, oblique="free")
        origins = ["free"]
    constraints = semantics.constraints if (semantics is not None and opts.owl_projection) else None
    mixins = ((SparseLeafV2Mixin,) if opts.sparse_leaf == "v2" else ()) + \
        ((ValidationPruningMixin,) if opts.validation_pruning else ()) + \
        ((OwlProjectionMixin,) if constraints else ()) + \
        ((ObliqueSplitMixin,) if ("free" in origins or "mlp" in origins or groups) else ()) + \
        ((ManifoldSamplingMixin,) if opts.sampler != "marginal" else ())
    if not mixins:
        return cls
    key = (cls, opts, groups, constraints)
    sub = _SUBCLASS_CACHE.get(key)
    if sub is None:
        sub = type(cls.__name__, mixins + (cls,), {"_v4_options": opts, "_v4_groups": groups or None,
                                                   **({"_v4_constraints": constraints} if constraints else {}), "__qualname__": cls.__qualname__,
                                                   "__module__": cls.__module__})
        _SUBCLASS_CACHE[key] = sub
    return sub


@contextlib.contextmanager
def v4_patched_trees(opts: Optional[AS4Options] = None, semantics=None):
    """Liga os mecanismos v4 às classes TREPAN usadas pelo executor (``core.benchmark.runner``). Omissões ⇒ não toca em nada."""
    import core.benchmark.runner as RB
    opts = opts or AS4Options()
    if opts.is_default:
        yield
        return
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier
    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = v4_tree_class(orig_o, opts, semantics), v4_tree_class(orig_r, opts, semantics)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r
