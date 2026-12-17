"""Hierarchia poziomów: podział środkowy 1->4, sąsiedzi ścian, cele (rzut na oryginał)."""
import numpy as np
import trimesh


def edge_structure(faces: np.ndarray):
    """Zwraca (uniq (E,2), inv (F,3) = id krawędzi półkrawędzi k=(v_k,v_k+1), ef (E,2) ściany; -1 = brak)."""
    F = len(faces)
    he = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1)
    uniq, inv = np.unique(np.sort(he, 2).reshape(-1, 2), axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(F, 3)
    ef = -np.ones((len(uniq), 2), np.int64)
    cnt = np.zeros(len(uniq), np.int64)
    for f, e in zip(np.repeat(np.arange(F), 3), inv.reshape(-1)):
        if cnt[e] < 2:                    # krawędź nierozmaitościowa: zostają 2 pierwsze ściany
            ef[e, cnt[e]] = f
        cnt[e] += 1
    return uniq, inv, ef


def face_neighbors(n_faces, inv, ef):
    """(F,3) sąsiadów; brak sąsiada (brzeg) -> sama ściana (plan, sekcja 2)."""
    ids = np.arange(n_faces)
    nb = np.empty((n_faces, 3), np.int64)
    for k in range(3):
        c = ef[inv[:, k]]
        other = np.where(c[:, 0] == ids, c[:, 1], c[:, 0])
        nb[:, k] = np.where(other < 0, ids, other)
    return nb


def build_level(verts, faces, orig: trimesh.Trimesh, clip_c=1.0):
    """Wszystko, co potrzebne dla jednej grubej siatki M0 względem znormalizowanego oryginału."""
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    V = len(verts)
    uniq, inv, ef_raw = edge_structure(faces)
    nbr0 = face_neighbors(len(faces), inv, ef_raw)
    ef = ef_raw.copy()
    ef[:, 1] = np.where(ef[:, 1] < 0, ef[:, 0], ef[:, 1])
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    mab, mbc, mca = V + inv[:, 0], V + inv[:, 1], V + inv[:, 2]
    f1 = np.stack([np.stack([a, mab, mca], 1), np.stack([mab, b, mbc], 1),
                   np.stack([mca, mbc, c], 1), np.stack([mab, mbc, mca], 1)], 1).reshape(-1, 3)
    uniq1, inv1, ef1 = edge_structure(f1)
    nbr1 = face_neighbors(len(f1), inv1, ef1)

    p, q = verts[uniq[:, 0]], verts[uniq[:, 1]]
    mid = (p + q) / 2
    ell = np.linalg.norm(p - q, axis=1)
    closest, _, _ = trimesh.proximity.closest_point(orig, mid)
    d = closest - mid
    dn = np.linalg.norm(d, axis=1)
    limit = clip_c * ell
    scale = np.where(dn > limit, limit / np.maximum(dn, 1e-12), 1.0)
    target = mid + d * scale[:, None]
    return dict(v0=verts.astype(np.float32), f0=faces, nbr0=nbr0, f1=f1, nbr1=nbr1,
                edge_pq=uniq, edge_faces=ef, target=target.astype(np.float32),
                n_clipped=int((dn > limit).sum()))
