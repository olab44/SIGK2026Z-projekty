"""Model B: GNN przesuwający wierzchołki siatki zdecymowanej (start = identyczność)."""
import torch
from torch import nn

from common.geometry import mean_edge_len_per_vertex, neighbor_mean_from_edges


class EdgeBlock(nn.Module):
    def __init__(self, c, e_dim=4):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * c + e_dim, c), nn.ReLU(), nn.Linear(c, c))
        self.upd = nn.Linear(2 * c, c)
        self.norm = nn.LayerNorm(c)

    def forward(self, h, edge_index, e):
        src, dst = edge_index
        m = self.msg(torch.cat([h[dst], h[src], e], -1))
        agg = neighbor_mean_from_edges(m, edge_index, h.shape[0])
        return h + torch.relu(self.norm(self.upd(torch.cat([h, agg], -1))))


class RefinerB(nn.Module):
    def __init__(self, hidden=128, layers=6, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.inp = nn.Linear(7, hidden)
        self.blocks = nn.ModuleList([EdgeBlock(hidden) for _ in range(layers)])
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, verts, vert_normals, edge_index):
        """Zwraca (nowe verts, Δ). Graf może być sklejony z wielu siatek."""
        l = mean_edge_len_per_vertex(verts, edge_index)
        src, dst = edge_index
        vec = verts[src] - verts[dst]
        e = torch.cat([vec / l[dst, None].clamp(min=1e-8),
                       (vec.norm(dim=-1) / l[dst].clamp(min=1e-8))[:, None]], -1)
        h = self.inp(torch.cat([verts, vert_normals, l[:, None]], -1))
        for blk in self.blocks:
            h = blk(h, edge_index, e)
        delta = torch.tanh(self.head(h)) * self.alpha * l[:, None]
        return verts + delta, delta
