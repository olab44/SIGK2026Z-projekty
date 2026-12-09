"""Enkodery chmur punktów (B,N,6) -> z ∈ (-1,1)^d (tanh)."""
import torch
from torch import nn


class PointNet(nn.Module):
    def __init__(self, d: int, in_dim: int = 6):
        super().__init__()
        dims = [in_dim, 64, 128, 256, 512]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Conv1d(a, b, 1), nn.BatchNorm1d(b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(512, d)

    def forward(self, x):
        h = self.mlp(x.transpose(1, 2)).max(-1).values
        return torch.tanh(self.head(h))


def knn_feature(x: torch.Tensor, k: int) -> torch.Tensor:
    """x (B,C,N) -> [x_j - x_i, x_i] (B,2C,N,k)."""
    d = torch.cdist(x.transpose(1, 2), x.transpose(1, 2))
    idx = d.topk(k, largest=False).indices                # (B,N,k)
    B, C, N = x.shape
    xt = x.transpose(1, 2)                                # (B,N,C)
    nb = xt[torch.arange(B, device=x.device)[:, None, None], idx]  # (B,N,k,C)
    ctr = xt.unsqueeze(2).expand(-1, -1, k, -1)
    return torch.cat([nb - ctr, ctr], -1).permute(0, 3, 1, 2)


class DGCNN(nn.Module):
    def __init__(self, d: int, k: int = 20, in_dim: int = 6):
        super().__init__()
        self.k = k
        dims = [in_dim, 64, 64, 128]
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(2 * a, b, 1, bias=False), nn.BatchNorm2d(b), nn.LeakyReLU(0.2))
            for a, b in zip(dims[:-1], dims[1:])])
        self.fuse = nn.Sequential(nn.Conv1d(sum(dims[1:]), 512, 1, bias=False),
                                  nn.BatchNorm1d(512), nn.LeakyReLU(0.2))
        self.head = nn.Linear(512, d)

    def forward(self, x):
        h = x.transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = conv(knn_feature(h, self.k)).max(-1).values
            feats.append(h)
        h = self.fuse(torch.cat(feats, 1)).max(-1).values
        return torch.tanh(self.head(h))


def make_encoder(name: str, d: int, k: int = 20) -> nn.Module:
    return {"pointnet": lambda: PointNet(d), "dgcnn": lambda: DGCNN(d, k)}[name]()
