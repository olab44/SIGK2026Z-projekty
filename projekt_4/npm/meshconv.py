"""Splot po siatce w stylu SubdivNet, niezmienniczy względem kolejności sąsiadów:
out_i = W0 f_i + W1 sum_j f_nj + W2 sum_j |f_nj - f_i|."""
from torch import nn


class MeshConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.w0, self.w1, self.w2 = nn.Linear(i, o), nn.Linear(i, o, bias=False), nn.Linear(i, o, bias=False)

    def forward(self, x, nbr):
        xn = x[nbr]                                           # (F,3,C)
        return self.w0(x) + self.w1(xn.sum(1)) + self.w2((xn - x[:, None]).abs().sum(1))


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv, self.bn = MeshConv(i, o), nn.BatchNorm1d(o)

    def forward(self, x, nbr):
        return nn.functional.relu(self.bn(self.conv(x, nbr)))
