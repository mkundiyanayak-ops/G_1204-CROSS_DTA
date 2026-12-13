from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor


@dataclass
class PaddedBatch:
    nodes: Tensor
    mask: Tensor
    pooled: Tensor


def to_dense_batch_from_graph(node_features: Tensor, batch_index: Tensor) -> Tuple[Tensor, Tensor]:
    """Convert a flattened PyG node tensor into a dense batch with a mask."""
    if node_features.dim() != 2:
        raise ValueError(f"Expected node_features to be 2D, got shape={tuple(node_features.shape)}")
    if batch_index.numel() == 0:
        return (
            node_features.new_zeros((0, 0, node_features.size(-1))),
            node_features.new_zeros((0, 0), dtype=torch.bool),
        )

    batch_size = int(batch_index.max().item()) + 1
    counts = torch.bincount(batch_index, minlength=batch_size)
    max_nodes = int(counts.max().item())
    hidden_dim = node_features.size(-1)

    dense = node_features.new_zeros((batch_size, max_nodes, hidden_dim))
    mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool, device=node_features.device)

    start = 0
    for graph_idx, count in enumerate(counts.tolist()):
        end = start + count
        if count > 0:
            dense[graph_idx, :count] = node_features[start:end]
            mask[graph_idx, :count] = True
        start = end

    return dense, mask


def masked_mean(sequence: Tensor, mask: Tensor) -> Tensor:
    mask = mask.to(sequence.dtype).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (sequence * mask).sum(dim=1) / denom
