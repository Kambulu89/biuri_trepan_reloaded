"""Opções da v4.5 e ligação à árvore v4. Com as omissões, ``v5_tree_class`` devolve a PRÓPRIA classe da v4 (identidade, logo igualdade bit a bit).

Nenhum ficheiro da v4 muda: a v4.5 deriva da classe que ``v4_tree_class`` constrói. Frente 1 (NÃO ontológica): ``sampler="mixed"``, que
falhou o diagnóstico e não entra na v4.5, e ``sampler="gmm_blocks"`` (1b).
Dataset-agnóstico: nada depende da identidade dos dados; as regras usam só propriedades medidas no treino (tipo das variáveis, nº de linhas).
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Dict, Optional

from core.as_trepan_v4 import AS4Options, _node_seed, v4_tree_class

SAMPLERS = ("v4", "mixed", "gmm_blocks")
V4_BASE = AS4Options(sampler="gmm", oblique="free", sparse_leaf="v2")          # a base v4 do produto (``core.reloaded_v4.BASE_OPTIONS``)
VERSION = "v4.5-dev"


@dataclasses.dataclass(frozen=True)
class AS5Options:
    """``v4``: configuração da árvore v4 sobre a qual se trabalha. As restantes opções são as da v4.5, desligadas por omissão."""

    v4: AS4Options = V4_BASE
    sampler: str = "v4"                  # frente 1: "v4", "mixed" (mistura de classes latentes) ou "gmm_blocks" (GMM da v4 com blocos one-hot)

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler deve ser um de {SAMPLERS}.")
        if self.sampler != "v4" and self.v4.sampler != "gmm":
            raise ValueError("os amostradores da v4.5 exigem v4.sampler='gmm': é o modelo usado quando não se aplicam.")

    @property
    def is_off(self) -> bool:
        return self.sampler == "v4"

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
    base = v4_tree_class(cls, opts.v4, semantics)
    if opts.is_off:
        return base
    sub = _SUBCLASS_CACHE.get((base, opts))
    if sub is None:
        sub = _SUBCLASS_CACHE[(base, opts)] = type(cls.__name__, (V5SamplingMixin, base),
                                                   {"_v5_options": opts, "__qualname__": cls.__qualname__, "__module__": cls.__module__})
    return sub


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
