"""Cross-modal graph construction and GATv2 predictor."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_mean_pool

EDGE_TYPES = ("LV", "LA", "VA")


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else vector


def build_cross_modal_graph(
    language: np.ndarray,
    visual: Sequence[np.ndarray],
    actions: Sequence[np.ndarray],
    score: float = 0.0,
    edge_types: Iterable[str] = EDGE_TYPES,
    add_self_loops: bool = False,
) -> Data:
    """Build one graph: language node, visual nodes, then action nodes.

    Edge attributes are cosine similarities mapped from [-1, 1] to [0, 1].
    LV, LA, and VA denote language-visual, language-action, and visual-action.
    """
    selected = set(edge_types)
    unknown = selected.difference(EDGE_TYPES)
    if unknown:
        raise ValueError(f"Unknown edge types: {sorted(unknown)}")

    nodes = [_unit(language)] + [_unit(v) for v in visual] + [_unit(a) for a in actions]
    if not nodes:
        raise ValueError("A graph must contain at least one node")
    dims = {n.shape[0] for n in nodes}
    if len(dims) != 1:
        raise ValueError(f"All node embeddings must have the same dimension, got {dims}")
    x = np.stack(nodes)
    n_visual = len(visual)
    n_actions = len(actions)
    v0 = 1
    a0 = 1 + n_visual
    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []

    def add_edge(src: int, dst: int) -> None:
        sim = float(np.dot(x[src], x[dst]))
        sources.append(src)
        targets.append(dst)
        weights.append((sim + 1.0) / 2.0)

    if "LV" in selected:
        for vi in range(n_visual):
            add_edge(0, v0 + vi)
            add_edge(v0 + vi, 0)
    if "LA" in selected:
        for ai in range(n_actions):
            add_edge(0, a0 + ai)
            add_edge(a0 + ai, 0)
    if "VA" in selected:
        for vi in range(n_visual):
            for ai in range(n_actions):
                add_edge(v0 + vi, a0 + ai)
                add_edge(a0 + ai, v0 + vi)
    if add_self_loops:
        for node_idx in range(len(nodes)):
            add_edge(node_idx, node_idx)

    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32).reshape(-1, 1)
    return Data(
        x=torch.from_numpy(x).float(),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([score], dtype=torch.float32),
    )


class CrossModalGATPredictor(nn.Module):
    """GATv2 graph-level score regressor used by the released method."""

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dim: int = 32,
        num_gnn_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.use_sigmoid = use_sigmoid
        intermediate_dim = min(256, embedding_dim // 8)
        self.node_encoder = nn.Sequential(
            nn.Linear(embedding_dim, intermediate_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gat_layers = nn.ModuleList()
        for layer_idx in range(num_gnn_layers):
            in_dim = hidden_dim if layer_idx == 0 else hidden_dim * num_heads
            concat = layer_idx < num_gnn_layers - 1
            self.gat_layers.append(
                GATv2Conv(
                    in_dim,
                    hidden_dim,
                    heads=num_heads,
                    concat=concat,
                    dropout=dropout,
                    edge_dim=1,
                    fill_value=0.0,
                )
            )
        self.gat_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        if use_sigmoid:
            self.mlp.add_module("sigmoid", nn.Sigmoid())

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = self.node_encoder(x)
        for layer in self.gat_layers:
            h = self.gat_dropout(F.relu(layer(h, edge_index, edge_attr=edge_attr)))
        return self.mlp(global_mean_pool(h, batch)).squeeze(-1)

    def mc_dropout_predict(self, x: torch.Tensor, edge_index: torch.Tensor,
                           edge_attr: torch.Tensor, batch: torch.Tensor | None = None,
                           samples: int = 10) -> torch.Tensor:
        """Return stochastic predictions shaped [samples, batch_size]."""
        if samples < 2:
            raise ValueError("MC-dropout requires at least 2 samples")
        self.train()
        with torch.no_grad():
            predictions = [self(x, edge_index, edge_attr, batch) for _ in range(samples)]
        self.eval()
        return torch.stack(predictions)
