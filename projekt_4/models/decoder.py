"""Dekoder: kod z -> deformacja ikosfery (stała topologia)."""
import torch
from torch import nn

from common.geometry import icosphere


class GraphBlock(nn.Module):
    """h + ReLU(W_self h + W_nb A h), A = znormalizowana macierz sąsiedztwa (gęsta, V<=642)."""

    def __init__(self, c):
        super().__init__()
        self.s, self.n = nn.Linear(c, c), nn.Linear(c, c, bias=False)
        self.norm = nn.LayerNorm(c)

    def forward(self, h, adj):
        return h + torch.relu(self.norm(self.s(h) + self.n(adj @ h)))


class IcoDecoder(nn.Module):
    def __init__(self, d: int, level: int = 2, graph_blocks: int = 3, hidden: int = 256):
        super().__init__()
        v0, faces, edge_index = icosphere(level)
        adj = torch.zeros(len(v0), len(v0))
        adj[edge_index[1], edge_index[0]] = 1.0
        adj = adj / adj.sum(1, keepdim=True)
        self.register_buffer("v0", v0)
        self.register_buffer("faces", faces)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("adj", adj)
        self.mlp = nn.Sequential(nn.Linear(d + 3, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 128), nn.ReLU())
        self.blocks = nn.ModuleList([GraphBlock(128) for _ in range(graph_blocks)])
        self.head = nn.Linear(128, 3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, z):
        B, V = z.shape[0], self.v0.shape[0]
        x = torch.cat([self.v0.expand(B, -1, -1), z[:, None, :].expand(-1, V, -1)], -1)
        h = self.mlp(x)
        for blk in self.blocks:
            h = blk(h, self.adj)
        return self.v0 + self.head(h)
