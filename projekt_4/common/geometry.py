"""Geometria różniczkowalna: ikosfera, próbkowanie powierzchni, Chamfer, laplasjan."""
import numpy as np
import torch
import trimesh


def icosphere(level: int):
    """Zwraca verts (V,3) float32, faces (F,3) int64, edge_index (2,E) (skierowane w obie strony).

    V = 10*4^L + 2, F = 20*4^L.
    """
    m = trimesh.creation.icosphere(subdivisions=level, radius=1.0)
    verts = torch.tensor(np.asarray(m.vertices), dtype=torch.float32)
    faces = torch.tensor(np.asarray(m.faces), dtype=torch.long)
    return verts, faces, faces_to_edge_index(faces)


def faces_to_edge_index(faces: torch.Tensor) -> torch.Tensor:
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    e = torch.cat([e, e.flip(1)], 0)
    e = torch.unique(e, dim=0)
    return e.t().contiguous()


def face_normals(verts: torch.Tensor, faces: torch.Tensor, normalize=True) -> torch.Tensor:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    n = torch.cross(b - a, c - a, dim=-1)
    return torch.nn.functional.normalize(n, dim=-1, eps=1e-12) if normalize else n


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    fn = face_normals(verts, faces, normalize=False)  # ważone polem
    out = torch.zeros_like(verts)
    for k in range(3):
        out.index_add_(0, faces[:, k], fn)
    return torch.nn.functional.normalize(out, dim=-1, eps=1e-12)


def sample_surface_diff(verts, faces, n, generator=None):
    """Próbkowanie po polu; punkty są liniową funkcją `verts` (gradient płynie).

    Zwraca (points (n,3), normals (n,3), face_idx (n,)).
    """
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = torch.cross(b - a, c - a, dim=-1)
    area = cross.norm(dim=-1) * 0.5
    probs = area.detach() + 1e-12
    idx = torch.multinomial(probs, n, replacement=True, generator=generator)
    r1 = torch.rand(n, 1, device=verts.device, generator=generator)
    r2 = torch.rand(n, 1, device=verts.device, generator=generator)
    s = r1.sqrt()
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    pts = w0 * a[idx] + w1 * b[idx] + w2 * c[idx]
    nrm = torch.nn.functional.normalize(cross[idx], dim=-1, eps=1e-12)
    return pts, nrm, idx


def chamfer(p: torch.Tensor, q: torch.Tensor):
    """p (...,N,3), q (...,M,3) -> (d_pq, d_qp, idx_pq, idx_qp).

    d_* to KWADRATY odległości do najbliższego sąsiada, kształt (...,N)/(...,M).
    """
    d = torch.cdist(p, q) ** 2
    d_pq, i_pq = d.min(-1)
    d_qp, i_qp = d.min(-2)
    return d_pq, d_qp, i_pq, i_qp


def uniform_laplacian(verts: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """v_i - średnia sąsiadów."""
    src, dst = edge_index
    s = torch.zeros_like(verts).index_add_(0, dst, verts[src])
    deg = torch.zeros(verts.shape[0], device=verts.device).index_add_(
        0, dst, torch.ones(dst.shape[0], device=verts.device)).clamp(min=1)
    return verts - s / deg[:, None]


def neighbor_mean(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    s = torch.zeros_like(x).index_add_(0, dst, x[src])
    deg = torch.zeros(x.shape[0], device=x.device).index_add_(
        0, dst, torch.ones(dst.shape[0], device=x.device)).clamp(min=1)
    return s / deg[:, None]


def edge_lengths(verts: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    return (verts[edge_index[0]] - verts[edge_index[1]]).norm(dim=-1)


def mean_edge_len_per_vertex(verts, edge_index):
    el = edge_lengths(verts, edge_index)[:, None]
    return neighbor_mean_from_edges(el, edge_index, verts.shape[0])[:, 0]


def neighbor_mean_from_edges(vals, edge_index, n):
    dst = edge_index[1]
    s = torch.zeros(n, vals.shape[1], device=vals.device).index_add_(0, dst, vals)
    deg = torch.zeros(n, device=vals.device).index_add_(
        0, dst, torch.ones(dst.shape[0], device=vals.device)).clamp(min=1)
    return s / deg[:, None]
