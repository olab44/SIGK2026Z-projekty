"""Dane NPM: gruba siatka M0 (decimate_mesh prowadzącego), poziom M1 z celami (rzut na oryginał), augmentacje."""
from pathlib import Path

import numpy as np
import torch
import trimesh

from common.io import load_mesh
from common.paths import DATA, DECIMATED, ORIGINAL_NORM, RAW, mesh_path
from data.decimate import decimate_mesh
from data.split import load_split
from npm.lod import build_level

NPM_DIR = DATA / "npm"            # coarse/ (pliki M0) i cache/ (tensory), poza gitem
GT_POOL = 20000


def coarse_file(rel: str, ratio: float):
    """Zwraca (ścieżka M0, użyte ratio, czy_fallback). ValueError z decimate_mesh -> ratio 0.10 (jawnie logowane)."""
    out = mesh_path(NPM_DIR / "coarse" / f"r{ratio:.4f}", rel)
    if out.exists():
        return out, ratio, False
    marker = out.with_suffix(".fallback")
    if marker.exists():
        return mesh_path(DECIMATED, rel), 0.10, True
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        decimate_mesh(RAW / rel, out, ratio=ratio, normalize=True)
        return out, ratio, False
    except ValueError as e:
        print(f"[NPM] {rel}: ratio {ratio} niemożliwe ({e}); fallback do 0.10")
        marker.write_text(str(e))
        return mesh_path(DECIMATED, rel), 0.10, True


def to_tensors(d):
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()}


class NPMData:
    """split: train | train_core | val | test. Wariant 0 = r0 (ewaluacja); trening losuje z `mults`."""

    def __init__(self, split, r0=0.025, mults=(1.0,), names=None, augment=False, clip_c=1.0, seed=0):
        self.names = list(names) if names is not None else load_split()[split]
        self.r0, self.augment, self.rng = r0, augment, np.random.default_rng(seed)
        self.orig = [load_mesh(mesh_path(ORIGINAL_NORM, r)) for r in self.names]
        self.gt, self.variants = [], []
        for rel, orig in zip(self.names, self.orig):
            p, fi = trimesh.sample.sample_surface(orig, GT_POOL, seed=np.random.default_rng(7))
            self.gt.append((torch.from_numpy(np.asarray(p, np.float32)),
                            torch.from_numpy(np.asarray(orig.face_normals[fi], np.float32))))
            vs = []
            for j, m in enumerate(mults):
                path, used, fb = coarse_file(rel, r0 * m)
                if fb and j > 0:
                    continue                       # wariant augmentacyjny pomijamy po cichu tylko dla j>0
                cache = NPM_DIR / "cache" / f"r{r0 * m:.4f}_c{clip_c}" / (rel.replace("/", "__") + ".pt")
                if cache.exists():
                    d = torch.load(cache, weights_only=False)
                else:
                    cm = load_mesh(path)
                    d = to_tensors(build_level(cm.vertices, cm.faces, orig, clip_c))
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(d, cache)
                d.update(path=str(path), ratio=used, fallback=fb, name=rel)
                vs.append(d)
            self.variants.append(vs)

    def __len__(self):
        return len(self.names)

    def get(self, i, variant=None):
        vs = self.variants[i]
        d = dict(vs[0] if variant is not None or not self.augment else vs[int(self.rng.integers(len(vs)))])
        d["gt_pts"], d["gt_nrm"] = self.gt[i]
        d["idx"] = i
        if self.augment:
            k = int(self.rng.integers(4))
            c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
            M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
            M = M @ np.diag([self.rng.choice([-1, 1]), self.rng.choice([-1, 1]), 1]).astype(np.float32)
            M = torch.from_numpy(M)
            for key in ("v0", "target", "gt_pts", "gt_nrm"):
                d[key] = d[key] @ M.T
            if float(torch.det(M)) < 0:            # odbicie: odwrócenie orientacji ścian
                d["f0"], d["f1"] = d["f0"][:, [0, 2, 1]], d["f1"][:, [0, 2, 1]]
        return d


def collate(samples):
    keys = ("v0", "f0", "nbr0", "edge_pq", "edge_faces", "f1", "nbr1", "target")
    acc = {k: [] for k in keys}
    old_idx, new_idx, f0_ptr, v1_ptr, f1_ptr = [], [], [0], [0], [0]
    vo = fo = v1o = f1o = 0
    for s in samples:
        V, F, E = len(s["v0"]), len(s["f0"]), len(s["edge_pq"])
        acc["v0"].append(s["v0"]); acc["target"].append(s["target"])
        acc["f0"].append(s["f0"] + vo); acc["nbr0"].append(s["nbr0"] + fo)
        acc["edge_pq"].append(s["edge_pq"] + vo); acc["edge_faces"].append(s["edge_faces"] + fo)
        acc["f1"].append(s["f1"] + v1o); acc["nbr1"].append(s["nbr1"] + f1o)
        old_idx.append(torch.arange(V) + v1o); new_idx.append(torch.arange(E) + v1o + V)
        vo += V; fo += F; v1o += V + E; f1o += 4 * F
        f0_ptr.append(fo); v1_ptr.append(v1o); f1_ptr.append(f1o)
    b = {k: torch.cat(v) for k, v in acc.items()}
    b.update(old_idx=torch.cat(old_idx), new_idx=torch.cat(new_idx), f0_ptr=f0_ptr, v1_ptr=v1_ptr,
             f1_ptr=f1_ptr, n=len(samples), gt=[(s["gt_pts"], s["gt_nrm"]) for s in samples],
             meta=[{k: s[k] for k in ("name", "path", "ratio", "fallback", "idx")} for s in samples])
    return b


def to_device(b, device):
    out = {}
    for k, v in b.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    out["gt"] = [(p.to(device), n.to(device)) for p, n in b["gt"]]
    out["target_v1"] = assemble(out["v0"], out["target"], out)   # dla kodera (nadawca zna oryginał)
    return out


def assemble(v_old, v_new, b):
    """Pozycje wierzchołków M1 w układzie [V stare | E nowe] per siatka."""
    n1 = b["v1_ptr"][-1]
    return v_old.new_zeros(n1, 3).index_copy(0, b["old_idx"], v_old).index_copy(0, b["new_idx"], v_new)
