"""Straty treningowe (kwadraty odległości); cel = znormalizowany oryginał."""
import torch

from common.geometry import chamfer, edge_lengths, sample_surface_diff, uniform_laplacian


def mesh_loss(verts, faces, edge_index, gt_points, gt_normals, w, n_samples=2048,
              signed_normals=True, delta=None, cd_l1=False):
    """Jedna siatka. w: słownik wag {cd, n, edge, lap, disp}. Zwraca (suma, dict składników)."""
    p, n, _ = sample_surface_diff(verts, faces, n_samples)
    d_pq, d_qp, i_pq, _ = chamfer(p, gt_points)
    if cd_l1:  # odległość zamiast kwadratu: zgodna z metryką oceny, mniej wrażliwa na odstające
        d_pq, d_qp = (d_pq + 1e-8).sqrt(), (d_qp + 1e-8).sqrt()
    comp = {"cd": d_pq.mean() + d_qp.mean()}
    cos = (n * gt_normals[i_pq]).sum(-1)
    comp["n"] = (1 - cos if signed_normals else 1 - cos.abs()).mean()
    comp["edge"] = (edge_lengths(verts, edge_index) ** 2).mean()
    comp["lap"] = (uniform_laplacian(verts, edge_index) ** 2).sum(-1).mean()
    comp["disp"] = (delta ** 2).sum(-1).mean() if delta is not None else verts.new_zeros(())
    total = sum(w.get(k, 0.0) * v for k, v in comp.items())
    return total, {k: float(v.detach()) for k, v in comp.items()}
