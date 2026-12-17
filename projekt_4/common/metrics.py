"""Metryki oceny: kod prowadzącego (kątowe RMSE) + Chamfer + stopień kompresji."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from common.io import file_size, raw_size
from common.seed import EVAL_SEED


def compression_ratio_file(orig_path, out_path) -> float:
    return file_size(orig_path) / file_size(out_path)


def compression_ratio_raw(orig_mesh, payload_bytes: int) -> float:
    return raw_size(orig_mesh) / payload_bytes


def chamfer_eval(mesh_a, mesh_b, n=10000, seed=EVAL_SEED):
    """Chamfer = mean NN(a->b) + mean NN(b->a). Zwraca (nieskwadratowy, skwadratowy)."""
    pa, _ = trimesh.sample.sample_surface(mesh_a, n, seed=np.random.default_rng(seed))
    pb, _ = trimesh.sample.sample_surface(mesh_b, n, seed=np.random.default_rng(seed + 1))
    d_ab, _ = cKDTree(pb).query(pa)
    d_ba, _ = cKDTree(pa).query(pb)
    return float(d_ab.mean() + d_ba.mean()), float((d_ab ** 2).mean() + (d_ba ** 2).mean())


def compute_normal_error(mesh_orig, mesh_comp, num_samples=10000):
    """Kod z polecenia (dodany import numpy). Metryka jest asymetryczna:
    zawsze wołać (znormalizowany oryginał, siatka skompresowana)."""
    points, face_indices = trimesh.sample.sample_surface(mesh_orig, num_samples)
    normals_orig = mesh_orig.face_normals[face_indices]
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, points)
    normals_comp = mesh_comp.face_normals[closest_faces]
    valid = ((np.linalg.norm(normals_orig, axis=1) > 1e-6) &
             (np.linalg.norm(normals_comp, axis=1) > 1e-6))
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]
    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))
    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg ** 2))),
    }


def normal_error_seeded(mesh_orig, mesh_comp, seed=EVAL_SEED, num_samples=10000):
    """Wrapper ustawiający seed (sample_surface bierze globalny RNG numpy)."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return compute_normal_error(mesh_orig, mesh_comp, num_samples)
    finally:
        np.random.set_state(state)


def normal_error_abs(mesh_orig, mesh_comp, seed=EVAL_SEED, num_samples=10000):
    """POMOCNICZY wariant (nie z polecenia): kąt niezależny od orientacji, arccos|n·n'|.
    Oryginały ModelNet mają nakładające się ściany o przeciwnej orientacji, więc
    wersja ze znakiem ma wysoką dolną granicę nawet dla oryginał vs oryginał."""
    rng = np.random.default_rng(seed)
    pts, fi = trimesh.sample.sample_surface(mesh_orig, num_samples, seed=rng)
    n0 = mesh_orig.face_normals[fi]
    _, _, cf = trimesh.proximity.closest_point(mesh_comp, pts)
    n1 = mesh_comp.face_normals[cf]
    ok = (np.linalg.norm(n0, axis=1) > 1e-6) & (np.linalg.norm(n1, axis=1) > 1e-6)
    a = np.degrees(np.arccos(np.clip(np.abs(np.sum(n0[ok] * n1[ok], axis=1)), 0, 1)))
    return float(np.sqrt(np.mean(a ** 2)))
