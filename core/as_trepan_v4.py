"""AS-TREPAN v4 — opções e ligação dos mecanismos v4 ao TREPAN (docs/v4_nextgen/PLANO_AS_TREPAN_V4.md, PR 4.1-a).

``core/as_trepan.py`` (v3.4.3) NÃO se altera. Este módulo acrescenta:

* ``AS4Options`` — dataclass congelada; TODAS as flags desligadas por omissão (``sampler = "marginal"``). Com as omissões nada é ligado:
  ``v4_patched_trees(AS4Options())`` não toca em nenhuma classe e as saídas são byte-idênticas às da ``main`` (contrato de equivalência).
* 1a (trilha AS, NÃO ontológica): ``sampler ∈ {marginal, copula, gmm}``. Ligação pelo gancho que já existe no Original
  (``_draw_membership_queries``): o modelo marginal que o TREPAN passaria ao sorteio é substituído por um ``ManifoldDistributionModel``
  ajustado às linhas reais do nó (se forem ≥ ``manifold_min_rows``) ou ao treino completo. As restantes decisões do TREPAN (modelo local,
  orçamento de consultas, fronteira, testes, paragem) ficam exatamente as do Original. A base ``O_manifold`` = Original + 1a.

Dataset-agnóstico: nenhum parâmetro depende da identidade, dimensão ou nº de classes do dataset.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Dict, Optional

import numpy as np

SAMPLERS = ("marginal", "copula", "gmm")
VERSION = "v4.1-a"


@dataclasses.dataclass(frozen=True)
class AS4Options:
    """Flags do AS-TREPAN v4. As omissões reproduzem exatamente o v3.4.3 / Original (nada é ligado)."""

    sampler: str = "marginal"            # 1a: "marginal" (Original), "copula" (cópula gaussiana) ou "gmm" (mistura gaussiana local)
    manifold_min_rows: int = 20          # 1a: mínimo de linhas reais no nó para ajustar a variedade local (abaixo: variedade do treino completo)
    gmm_max_components: int = 5          # 1a: teto global de componentes do GMM (escolha por BIC em 1..teto)

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler deve ser um de {SAMPLERS}.")
        if int(self.manifold_min_rows) < 3:
            raise ValueError("manifold_min_rows deve ser ≥ 3.")
        if int(self.gmm_max_components) < 1:
            raise ValueError("gmm_max_components deve ser ≥ 1.")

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


_SUBCLASS_CACHE: Dict[tuple, type] = {}


def v4_tree_class(cls: type, opts: AS4Options) -> type:
    """Classe TREPAN com os mecanismos v4 ligados; com as omissões devolve a PRÓPRIA ``cls`` (identidade)."""
    if opts.sampler == "marginal":
        return cls
    key = (cls, opts)
    sub = _SUBCLASS_CACHE.get(key)
    if sub is None:
        sub = type(cls.__name__, (ManifoldSamplingMixin, cls), {"_v4_options": opts, "__qualname__": cls.__qualname__,
                                                                 "__module__": cls.__module__})
        _SUBCLASS_CACHE[key] = sub
    return sub


@contextlib.contextmanager
def v4_patched_trees(opts: Optional[AS4Options] = None):
    """Liga os mecanismos v4 às classes TREPAN usadas pelo executor (``core.benchmark.runner``). Omissões ⇒ não toca em nada."""
    import core.benchmark.runner as RB
    opts = opts or AS4Options()
    if opts.is_default:
        yield
        return
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier
    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = v4_tree_class(orig_o, opts), v4_tree_class(orig_r, opts)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r
