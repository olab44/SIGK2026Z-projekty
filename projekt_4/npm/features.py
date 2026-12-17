"""13 cech ściany: pole, 3 kąty, 3 iloczyny (normalna ściany · normalne wierzchołków), środek, normalna."""
import torch


def _angle(p, q, r):
    u, w = q - p, r - p
    cos = (u * w).sum(-1) / (u.norm(dim=-1) * w.norm(dim=-1)).clamp(min=1e-12)
    return torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))


@torch.no_grad()
def face_features(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = torch.cross(b - a, c - a, dim=-1)
    area2 = cr.norm(dim=-1)
    n = cr / area2.clamp(min=1e-12)[:, None]
    angs = torch.stack([_angle(a, b, c), _angle(b, c, a), _angle(c, a, b)], 1)
    vn = torch.zeros_like(v)
    for k in range(3):                                    # normalne wierzchołków ważone kątem
        vn.index_add_(0, f[:, k], n * angs[:, k:k + 1])
    vn = torch.nn.functional.normalize(vn, dim=-1, eps=1e-12)
    dots = torch.stack([(n * vn[f[:, k]]).sum(-1) for k in range(3)], 1)
    return torch.cat([(area2 / 2)[:, None], angs, dots, (a + b + c) / 3, n], 1)
