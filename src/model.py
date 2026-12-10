
"""GraphSAGE encoder and MLP link decoder for temporal link prediction."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from .config import NODE_FEATURES, PAIR_FEATURES


class GraphSAGEEncoder(nn.Module):
    """Project node features and apply two mean-aggregator GraphSAGE layers."""

    def __init__(
        self,
        in_channels: Optional[int] = None,
        hidden_channels: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        if in_channels is None:
            in_channels = len(NODE_FEATURES)

        if in_channels <= 0 or hidden_channels <= 0:
            raise ValueError("Dimensi fitur harus positif.")

        if not 0 <= dropout < 1:
            raise ValueError("Dropout harus berada pada rentang [0, 1).")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout

        # Input projection: 6 -> 64
        self.input_proj = nn.Linear(
            in_channels,
            hidden_channels
        )

        # GraphSAGE layer 1
        self.sage1 = SAGEConv(
            hidden_channels,
            hidden_channels,
            aggr="mean"
        )

        # GraphSAGE layer 2
        self.sage2 = SAGEConv(
            hidden_channels,
            hidden_channels,
            aggr="mean"
        )

    def forward(self, x, edge_index):

        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError("Dimensi fitur node tidak sesuai.")

        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index harus berbentuk [2, E].")

        # Linear preprocessing
        h = F.relu(self.input_proj(x))

        # GraphSAGE layer 1
        h = self.sage1(h, edge_index)
        h = F.relu(h)
        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training
        )

        # GraphSAGE layer 2
        h = self.sage2(h, edge_index)
        h = F.relu(h)
        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training
        )

        return h


class MLPLinkDecoder(nn.Module):
    """Decode two node embeddings and pair features into raw logits."""

    def __init__(
        self,
        hidden_channels: int = 64,
        pair_channels: Optional[int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()

        if pair_channels is None:
            pair_channels = len(PAIR_FEATURES)

        if hidden_channels <= 0 or pair_channels < 0:
            raise ValueError("Dimensi decoder tidak valid.")

        self.hidden_channels = hidden_channels
        self.pair_channels = pair_channels
        self.dropout = dropout

        # 64 + 64 + 5 = 133
        self.lin1 = nn.Linear(
            2 * hidden_channels + pair_channels,
            hidden_channels
        )

        # 64 -> 1
        self.lin2 = nn.Linear(hidden_channels, 1)

    def forward(
        self,
        node_embeddings,
        pair_index,
        pair_features
    ):

        if pair_index.ndim != 2 or pair_index.size(0) != 2:
            raise ValueError("pair_index harus berbentuk [2, N].")

        if pair_features.ndim != 2:
            raise ValueError("pair_features harus berupa tensor 2D.")

        if pair_features.size(0) != pair_index.size(1):
            raise ValueError("Jumlah pasangan tidak sesuai.")

        if pair_features.size(1) != self.pair_channels:
            raise ValueError("Jumlah fitur pasangan tidak sesuai.")

        pair_index = pair_index.to(
            device=node_embeddings.device,
            dtype=torch.long
        )

        pair_features = pair_features.to(
            device=node_embeddings.device,
            dtype=node_embeddings.dtype
        )

        if pair_index.numel() > 0:
            if pair_index.min() < 0:
                raise ValueError("Indeks node tidak boleh negatif.")

            if pair_index.max() >= node_embeddings.size(0):
                raise ValueError("Indeks node melebihi jumlah embedding.")

        # Ambil embedding pemain A dan B
        h_a = node_embeddings[pair_index[0]]
        h_b = node_embeddings[pair_index[1]]

        # Representasi pasangan
        z = torch.cat(
            [
                torch.abs(h_a - h_b),
                h_a * h_b,
                pair_features
            ],
            dim=1
        )

        # MLP
        h = F.relu(self.lin1(z))

        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training
        )

        # Raw logits, TANPA sigmoid
        logits = self.lin2(h).squeeze(-1)

        return logits


class GraphSAGEModel(nn.Module):
    """Full model: GraphSAGE Encoder + MLP Link Decoder."""

    def __init__(
        self,
        in_channels: Optional[int] = None,
        pair_channels: Optional[int] = None,
        hidden_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()

        if in_channels is None:
            in_channels = len(NODE_FEATURES)

        if pair_channels is None:
            pair_channels = len(PAIR_FEATURES)

        self.in_channels = in_channels
        self.pair_channels = pair_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout

        self.encoder = GraphSAGEEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            dropout=dropout
        )

        self.decoder = MLPLinkDecoder(
            hidden_channels=hidden_channels,
            pair_channels=pair_channels,
            dropout=dropout
        )

    def encode(self, x, edge_index):
        """Menghasilkan embedding seluruh node."""
        return self.encoder(x, edge_index)

    def decode(self, node_embeddings, pair_index, pair_features):
        """Menghasilkan logit pasangan pemain."""
        return self.decoder(
            node_embeddings,
            pair_index,
            pair_features
        )

    def forward(self, x, edge_index, pair_index, pair_features):

        embeddings = self.encode(x, edge_index)

        logits = self.decode(
            embeddings,
            pair_index,
            pair_features
        )

        return logits
