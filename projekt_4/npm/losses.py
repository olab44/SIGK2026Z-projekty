"""L = L_corr + alpha L_jac + beta L_sp (+ opcjonalnie dodatki aux: Chamfer i normalne względem oryginału)."""
import torch

from common.geometry import chamfer, sample_surface_diff
from npm.data import assemble


def jacobian_loss(v_true, v_pred, f1, clip=10.0):
    def frames(v):
        a, b, c = v[f1[:, 0]], v[f1[:, 1]], v[f1[:, 2]]
        e1, e2 = b - a, c - a
        cr = torch.cross(e1, e2, dim=-1)
        area2 = cr.norm(dim=-1)
        n = cr / area2.clamp(min=1e-12)[:, None]
        return torch.stack([e1, e2, n], -1), area2, e1.norm(dim=-1) * e2.norm(dim=-1)
    A, area2, lens = frames(v_true)
    B, _, _ = frames(v_pred)
    valid = area2 > 0.05 * lens.clamp(min=1e-12)            # pomijamy zdegenerowane trójkąty prawdy
    eye = torch.eye(3, device=A.device)
    J = B[valid] @ torch.linalg.inv(A[valid] + 1e-6 * eye)
    return (J - eye).norm(dim=(1, 2)).clamp(max=clip).mean()


def aux_losses(v1_pred, b, n_samples=2048):
    cd, nl = 0.0, 0.0
    for i in range(b["n"]):
        lo, hi = b["v1_ptr"][i], b["v1_ptr"][i + 1]
        flo, fhi = b["f1_ptr"][i], b["f1_ptr"][i + 1]
        v, f = v1_pred[lo:hi], b["f1"][flo:fhi] - lo
        gp, gn = b["gt"][i]
        sel = torch.randperm(len(gp), device=gp.device)[:4096]
        gp, gn = gp[sel], gn[sel]
        p, n, _ = sample_surface_diff(v, f, n_samples)
        d_pq, d_qp, i_pq, _ = chamfer(p, gp)
        cd = cd + (d_pq + 1e-8).sqrt().mean() + (d_qp + 1e-8).sqrt().mean()
        nl = nl + (1 - (n * gn[i_pq]).sum(-1).abs()).mean()
    return cd / b["n"], nl / b["n"]


def npm_loss(b, pred_new, f0_raw, cfg):
    corr = (pred_new - b["target"]).norm(dim=-1).mean()
    v1p, v1t = assemble(b["v0"], pred_new, b), assemble(b["v0"], b["target"], b)
    jac = jacobian_loss(v1t, v1p, b["f1"])
    sp = f0_raw.abs().sum(-1).mean()
    parts = {"corr": corr, "jac": jac, "sp": sp}
    total = corr + cfg["alpha"] * jac + cfg["beta"] * sp
    if cfg["aux_cd"] > 0 or cfg["aux_n"] > 0:
        acd, an = aux_losses(v1p, b)
        parts.update(aux_cd=acd, aux_n=an)
        total = total + cfg["aux_cd"] * acd + cfg["aux_n"] * an
    return total, {k: float(v.detach()) for k, v in parts.items()}
