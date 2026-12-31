"""Opções da v4.5 e ligação à árvore v4. Com as omissões, ``v5_tree_class`` devolve a PRÓPRIA classe da v4 (identidade, logo igualdade bit a bit).

Nenhum ficheiro da v4 muda: a v4.5 deriva da classe que ``v4_tree_class`` constrói. Frente 1 (NÃO ontológica): ``sampler="mixed"``, que
falhou o diagnóstico e não entra na v4.5, e ``sampler="gmm_blocks"`` (1b).
Frente 2 (NÃO ontológica): ``refinement`` e ``soft_leaves`` (``core/v5/multiclass_refinement.py``).
Dataset-agnóstico: nada depende da identidade dos dados; as regras usam só propriedades medidas no treino (tipo das variáveis, nº de linhas).
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Dict, Optional

from core.as_trepan_v4 import AS4Options, _node_seed, v4_tree_class

SAMPLERS = ("v4", "mixed", "gmm_blocks")
V4_BASE = AS4Options(sampler="gmm", oblique="free", sparse_leaf="v2")          # a base v4 do produto (``core.reloaded_v4.BASE_OPTIONS``)
SOFT_LEAVES = ("v4", "shrunk")
VERSION = "v4.5-dev"


@dataclasses.dataclass(frozen=True)
class AS5Options:
    """``v4``: configuração da árvore v4 sobre a qual se trabalha. As restantes opções são as da v4.5, desligadas por omissão."""

    v4: AS4Options = V4_BASE
    sampler: str = "v4"                  # frente 1: "v4", "mixed" (mistura de classes latentes) ou "gmm_blocks" (GMM da v4 com blocos one-hot)
    refinement: bool = False             # frente 2: expansões extra, sem poda, validadas em consultas novas
    refine_fraction: float = 0.25        # frente 2: teto de nós e de consultas a mais (o controlo ``v4+nós`` recebe o mesmo)
    refine_priority_queries: int = 100   # frente 2: consultas novas por folha para medir E(n)
    refine_accept_queries: int = 400     # frente 2: outras consultas novas para aceitar ou recusar a expansão
    soft_leaves: str = "v4"              # frente 2: "v4" ou "shrunk" (folhas multiclasse encolhidas para o nó-pai)

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler deve ser um de {SAMPLERS}.")
        if self.sampler != "v4" and self.v4.sampler != "gmm":
            raise ValueError("os amostradores da v4.5 exigem v4.sampler='gmm': é o modelo usado quando não se aplicam.")
        if not 0.0 < float(self.refine_fraction) <= 0.25:
            raise ValueError("refine_fraction deve estar em ]0; 0,25].")
        if int(self.refine_priority_queries) < 2 or int(self.refine_accept_queries) < 30:
            raise ValueError("refine_priority_queries deve ser ≥ 2 e refine_accept_queries ≥ 30.")
        if self.soft_leaves not in SOFT_LEAVES:
            raise ValueError(f"soft_leaves deve ser um de {SOFT_LEAVES}.")
        if self.soft_leaves == "shrunk" and self.v4.sparse_leaf != "v2":
            raise ValueError("soft_leaves='shrunk' exige v4.sparse_leaf='v2'.")
        if self.refinement and self.v4.validation_pruning:
            raise ValueError("refinement não se combina com validation_pruning: a árvore da v4 tem de ficar intacta.")

    @property
    def is_off(self) -> bool:
        return self.sampler == "v4" and not self.refinement and self.soft_leaves == "v4"

    def to_dict(self) -> Dict[str, object]:
        return dict(dataclasses.asdict(self), version=VERSION)


class V5SamplingMixin:
    """Troca o modelo de amostragem da v4 pelo escolhido. Onde ele não se aplica fica exatamente o GMM da v4: ``mixed`` sem variáveis
    discretas no treino, ``gmm_blocks`` sem blocos one-hot no treino."""

    def fit(self, X, *args, **kwargs):
        import numpy as np
        from core.v5.discrete_manifold_sampler import infer_schema
        self._v5_schema = infer_schema(np.asarray(X, dtype=float))
        return super().fit(X, *args, **kwargs)

    def _v4_model_for(self, node):
        import numpy as np
        kind = self._v5_options.sampler
        schema, opts, audit = self._v5_schema, self._v4_options, self.v4_sampler_audit_
        if not (schema.has_discrete if kind == "mixed" else schema.blocks):
            return super()._v4_model_for(node)
        audit.update(sampler=kind, onehot_blocks=len(schema.blocks))
        real = np.asarray(node.real_X, dtype=float)
        local = len(real) >= int(opts.manifold_min_rows)
        key = int(node.node_id) if local else -1
        model = self._v4_models.get(key)
        if model is None:
            seed, teto = _node_seed(self.random_state, key + 1), opts.gmm_max_components
            if kind == "mixed":
                from core.v5.discrete_manifold_sampler import DiscreteManifoldModel
                model = DiscreteManifoldModel(schema, random_state=seed, max_components=teto)
            else:
                from core.v5.block_gmm_sampler import BlockGMMModel
                model = BlockGMMModel(schema.blocks, random_state=seed, gmm_max_components=teto)
            model.fit(real if local else self._v4_fit_X)
            self._v4_models[key] = model
            audit["nodes_local" if local else "nodes_global"] += 1
        return model


_SUBCLASS_CACHE: Dict[tuple, type] = {}


def v5_tree_class(cls: type, opts: Optional[AS5Options] = None, semantics=None) -> type:
    opts = opts or AS5Options()
    if opts.is_off:
        return v4_tree_class(cls, opts.v4, semantics)

    def derive(base, *mixins):
        key = (base, opts, mixins)
        if key not in _SUBCLASS_CACHE:
            _SUBCLASS_CACHE[key] = type(cls.__name__, mixins + (base,), {"_v5_options": opts, "__qualname__": cls.__qualname__,
                                                                        "__module__": cls.__module__})
        return _SUBCLASS_CACHE[key]

    from core.v5.multiclass_refinement import RefinementMixin, V5SoftLeafMixin
    grown = derive(cls, RefinementMixin) if opts.refinement else cls             # por baixo dos mecanismos da v4, que assim também o servem
    # o amostrador primeiro: o ``fit`` das folhas salta o ``SparseLeafV2Mixin`` e tudo o que estivesse entre os dois
    top = ((V5SamplingMixin,) if opts.sampler != "v4" else ()) + ((V5SoftLeafMixin,) if opts.soft_leaves == "shrunk" else ())
    base = v4_tree_class(grown, opts.v4, semantics)
    return derive(base, *top) if top else base


@contextlib.contextmanager
def v5_patched_trees(opts: Optional[AS5Options] = None, semantics=None):
    """Como ``v4_patched_trees``, com a classe da v4.5. Desligada, liga exatamente as classes da v4."""
    import core.benchmark.runner as RB
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier
    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = v5_tree_class(orig_o, opts, semantics), v5_tree_class(orig_r, opts, semantics)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r


__all__ = ["AS5Options", "V4_BASE", "V5SamplingMixin", "v5_tree_class", "v5_patched_trees"]
