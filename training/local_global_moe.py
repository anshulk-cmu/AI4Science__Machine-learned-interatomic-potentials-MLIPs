"""Per-atom routing from two joined compositions: local and structure-global (Local+Global), or local and the
atom's own element (Element+Local)."""
from __future__ import annotations

import torch
from torch import nn

from fairchem.core.common.registry import registry

from training.local_moe import eSCNMDLocalMoeBackbone


@registry.register_model("escnmd_local_global_moe_backbone")
class eSCNMDLocalGlobalMoeBackbone(eSCNMDLocalMoeBackbone):
    """Route on [local composition, global composition, charge/spin/task context].

    Both compositions share one element embedding. Global means use the atoms of
    each structure (UMA 1.1's N divisor), never all atoms in a minibatch. Experts
    still mix per receiving atom through LocalMOLE, so merging into a single
    structure-level linear layer and graph parallelism remain unsupported.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        first = self.routing_mlp[0]
        self.routing_mlp[0] = nn.Linear(
            first.in_features + self.composition_embedding.embedding_dim,
            first.out_features,
            bias=first.bias is not None,
            device=first.weight.device,
            dtype=first.weight.dtype,
        )

    def _composition_features(self, embeddings, batch, neighbors, nsystems):
        local = super()._composition_features(embeddings, batch, neighbors, nsystems)
        totals = embeddings.new_zeros(nsystems, embeddings.shape[-1]).index_add(0, batch, embeddings)
        counts = torch.bincount(batch, minlength=nsystems).to(embeddings.dtype)
        global_mean = totals / counts[:, None]
        return torch.cat((local, global_mean[batch]), dim=-1)


@registry.register_model("escnmd_element_local_moe_backbone")
class eSCNMDElementLocalMoeBackbone(eSCNMDLocalGlobalMoeBackbone):
    """Route on [local composition, own element embedding, charge/spin/task context].

    Local+Global with e(Z_i) in place of the structure mean: the same first-layer width and parameter count, but
    every router input is local, so far fragments stay additive beyond max(cutoff, routing radius).
    """

    def _composition_features(self, embeddings, batch, neighbors, nsystems):
        local = eSCNMDLocalMoeBackbone._composition_features(self, embeddings, batch, neighbors, nsystems)
        return torch.cat((local, embeddings), dim=-1)
