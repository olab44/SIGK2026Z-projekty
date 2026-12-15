"""Trening na 40 obiektach. Każdy wariant inicjalizuje nową sieć i optymalizator AdamW."""

import csv
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import trimesh
from data.split import load_split
from scipy.spatial import cKDTree

from .adaptive import ResidualNet
from .adaptive import features as adaptive_features
from .candidate import RATIOS, Codec, inputs, topology
from .dataset import graphs, source
from .details import Details
from .network import Autoencoder, partition
from .outline import FRAMES, Silhouettes
from .pool import features

SEED = 0
ADAPT_WEIGHTS = {"chamfer": 0.0, "silhouette": 0.12}
EXTRAS = {
    "base": (),
    "sil": ("sil",),
    "depth": ("depth",),
    "edge": ("edge",),
    "full": ("sil", "depth", "edge"),
    "multi": ("sil", "depth", "edge"),
}
WEIGHTS = {"cd": 1.0, "normal": 0.004, "rate": 0.001, "sil": 0.12, "depth": 0.35, "edge": 0.35}


def chamfer_loss(delta, sample):
    """Recompute nearest neighbours each step. Gradients flow through the matched points."""
    src, tree, pts, idx, w = sample
    pred = pts + (delta[idx] * w[:, :, None]).sum(1)
    xyz = pred.detach().numpy()
    a = tree.query(xyz)[1]
    b = cKDTree(xyz).query(src.numpy())[1]
    return 0.5 * ((pred - src[a]).norm(dim=1).mean() + (pred[b] - src).norm(dim=1).mean())


def _fit_adaptive(trainset, weight, dest, seed=0):
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    camera_rng = np.random.default_rng(719)
    model = ResidualNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    log = []
    for step in range(1, 301):
        opt.zero_grad()
        cd = sil = 0.0
        for i in rng.choice(len(trainset), 4, replace=False):
            feat, sample, shapes = trainset[i]
            delta = model(*feat)
            cd = cd + chamfer_loss(delta, sample) / 4
            if weight:
                views = camera_rng.choice(len(FRAMES), 2, replace=False)
                sil = sil + shapes.loss(delta, views) / 4
        loss = cd + weight * sil
        loss.backward()
        if not torch.isfinite(loss) or not all(
            torch.isfinite(p.grad).all() for p in model.parameters()
        ):
            raise ValueError(f"Nonfinite loss or gradient on step {step}")
        opt.step()
        log.append(
            {
                "step": step,
                "weight": weight,
                "chamfer": cd.item(),
                "silhouette": float(sil.detach()) if weight else 0.0,
                "loss": loss.item(),
            }
        )
        if step % 50 == 0:
            print(
                f"{dest.stem:11}  {step:3}/300   strata {loss.item():.6f}   "
                f"geometria {cd.item():.6f}   czas {time.perf_counter() - start:.1f} s",
                flush=True,
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(dest.with_suffix(".csv"), index=False)
    torch.save(model.eval().state_dict(), dest)


def train_adaptive(run):
    torch.set_num_threads(2)
    dest = run / "adaptive"
    split = load_split()
    assert len(set(split["train"])) == 40 and not set(split["train"]) & set(split["test"])
    examples = []
    for i, name in enumerate(split["train"]):
        orig, candidates = graphs(name)
        src = trimesh.sample.sample_surface(orig, 4096, seed=300 + 2 * i)[0]
        for profile in ("small", "detail"):
            mesh = candidates[profile]
            feat = adaptive_features(orig, mesh, 100 + 2 * i)
            pts, fi, w = trimesh.sample.sample_surface(
                mesh, 4096, seed=301 + 2 * i, return_barycentric=True
            )
            sample = (
                torch.Tensor(src),
                cKDTree(src),
                torch.Tensor(pts),
                torch.tensor(mesh.faces[fi], dtype=torch.long),
                torch.Tensor(w),
            )
            examples.append((feat, sample, Silhouettes(orig, mesh)))
    print("Liczba grafów treningowych", len(examples), flush=True)
    for method, weight in ADAPT_WEIGHTS.items():
        path = dest / (method + ".pt")
        _fit_adaptive(examples, weight, path, seed=SEED)
    config = {
        "train": split["train"],
        "profiles": ["small", "detail"],
        "seed": SEED,
        "weights": ADAPT_WEIGHTS,
        "steps": 300,
        "lr": 0.005,
        "batch": 4,
        "source": "normalized original OFF only",
    }
    (dest / "manifest.json").write_text(json.dumps(config, indent=2))


def _examples_b():
    data = []
    splits = load_split()
    names = splits["train"]
    assert len(set(names)) == 40 and not set(names) & set(splits["test"])
    for i, name in enumerate(names):
        orig, pooled = graphs(name)
        src = trimesh.sample.sample_surface(orig, 4096, seed=300 + 2 * i)[0]
        for m in pooled.values():
            feat = features(orig, m, seed=100 + 2 * i)
            graph = partition(m.faces, len(m.vertices))
            pts, fi, w = trimesh.sample.sample_surface(
                m, 4096, seed=301 + 2 * i, return_barycentric=True
            )
            sample = (
                torch.Tensor(src),
                cKDTree(src),
                torch.Tensor(pts),
                torch.tensor(m.faces[fi], dtype=torch.long),
                torch.Tensor(w),
            )
            data.append(
                (
                    feat,
                    graph,
                    sample,
                    torch.tensor(m.faces, dtype=torch.long),
                    torch.tensor(m.face_normals, dtype=torch.float32),
                    torch.Tensor(m.area_faces / m.area),
                )
            )
    return data


def train_b(run):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = _examples_b()
    print("Liczba grafów treningowych", len(data), flush=True)
    net = Autoencoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    log = []
    start = time.monotonic()
    for step in range(1, 401):
        opt.zero_grad()
        cd = rate = orientation = 0.0
        for ix in rng.choice(len(data), 4, replace=False):
            feat, graph, sample, faces, normals, area = data[ix]
            xyz, nll = net(feat, graph, int(rng.choice([8, 10, 12])))
            cd = cd + chamfer_loss(xyz - feat[0], sample) / 4
            rate = rate + nll / 4
            p, q, r = xyz[faces].unbind(1)
            normal = torch.nn.functional.normalize(torch.linalg.cross(q - p, r - p), eps=1e-8)
            orientation = orientation + ((1.0 - (normals * normal).sum(1)) * area).sum() / 4
        loss = cd + 0.001 * rate + 0.004 * orientation
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        log.append(
            {
                "step": step,
                "loss": loss.item(),
                "distance": cd.item(),
                "prediction_nll": rate.item(),
                "normal_change": orientation.item(),
            }
        )
        if step % 100 == 0:
            avg = np.mean([r["loss"] for r in log[-100:]])
            print(
                f"B   {step:3}/400   średnia ze 100 kroków {avg:.6f}   czas {time.monotonic() - start:.1f} s",
                flush=True,
            )
    dest = run / "b"
    dest.mkdir(exist_ok=True, parents=True)
    torch.save(net.eval().state_dict(), dest / "encoder.pt")
    torch.save(net.decoder.state_dict(), dest / "decoder.pt")
    pd.DataFrame(log).to_csv(dest / "training.csv", index=False)
    (dest / "training.json").write_text(
        json.dumps(
            {
                "seed": 0,
                "steps": 400,
                "batch": 4,
                "lr": 0.004,
                "train": load_split()["train"],
                "bits": [8, 10, 12],
                "parameters": sum(p.numel() for p in net.parameters()),
                "decoder_parameters": sum(p.numel() for p in net.decoder.parameters()),
            },
            indent=2,
        )
    )


class Example:
    def __init__(self, src, graph, pct, i):
        self.feat = inputs(src, graph, pct, 100 + 2 * i)
        self.partition = partition(graph.faces, len(graph.vertices))
        pts = trimesh.sample.sample_surface(src, 2048, seed=300 + 2 * i)[0]
        xyz, fi, w = trimesh.sample.sample_surface(
            graph, 2048, seed=301 + 2 * i, return_barycentric=True
        )
        self.sample = (
            torch.Tensor(pts),
            cKDTree(pts),
            torch.Tensor(xyz),
            torch.tensor(graph.faces[fi], dtype=torch.long),
            torch.Tensor(w),
        )
        self.faces = torch.tensor(graph.faces, dtype=torch.long)
        self.normals = torch.tensor(graph.face_normals, dtype=torch.float32)
        self.area = torch.Tensor(graph.area_faces / graph.area)
        self.outline = Silhouettes(src, graph)
        self.details = Details(src, graph)

    def loss(self, net, bits, extra, view):
        xyz, nll = net(self.feat, self.partition, bits)
        delta = xyz - self.feat[0]
        p, q, r = xyz[self.faces].unbind(1)
        normal = torch.nn.functional.normalize(torch.linalg.cross(q - p, r - p), eps=1e-8)
        out = {
            "cd": chamfer_loss(delta, self.sample),
            "normal": ((1.0 - (self.normals * normal).sum(1)) * self.area).sum(),
            "rate": nll,
        }
        if "sil" in extra:
            out["sil"] = self.outline.loss(delta, [view])
        if "depth" in extra:
            out["depth"] = self.details.depth_loss(xyz, view)
        if "edge" in extra:
            out["edge"] = self.details.edge_loss(xyz)
        return out


@lru_cache(maxsize=160)
def _example_c(name, pct, index):
    # Wspólne przykłady dla wariantów różniących się wyłącznie funkcją straty.
    orig = source(name)
    return Example(orig, topology(orig, pct), pct, index)


def train_c(run, which, steps=300):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    profiles = np.random.default_rng(35)
    views = np.random.default_rng(719)
    dest = run / "c"
    dest.mkdir(exist_ok=True, parents=True)
    split = load_split()
    names = split["train"]
    assert len(set(names)) == 40 and not set(names).intersection(split["test"])
    ratios = RATIOS if which == "multi" else (10,)
    objectives = EXTRAS[which]
    data = {}
    for i, name in enumerate(names):
        for pct in ratios:
            data[i, pct] = _example_c(name, pct, i)
    print(which, "· grafy", len(data), "· limit ścian", list(ratios), "%", flush=True)
    model = Codec()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    log = []
    selections = {p: 0 for p in ratios}
    for step in range(1, steps + 1):
        opt.zero_grad()
        losses = {}
        for i in rng.choice(len(names), 4, replace=False):
            pct = int(profiles.choice(ratios)) if which == "multi" else 10
            selections[pct] += 1
            terms = data[i, pct].loss(
                model, int(rng.choice([10, 12, 14])), objectives, int(views.integers(12))
            )
            for key, term in terms.items():
                losses[key] = losses.get(key, 0.0) + term / 4
        loss = sum(WEIGHTS[k] * v for k, v in losses.items())
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite objective at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        log.append(dict(step=step, total=loss.item(), **{k: v.item() for k, v in losses.items()}))
        if step % 50 == 0:
            avg = np.mean([r["total"] for r in log[-50:]])
            print(
                f"{step:3}/{steps}   średnia z 50 kroków {avg:.6f}   czas {time.perf_counter() - start:.1f} s",
                flush=True,
            )
    torch.save(model.eval().state_dict(), dest / (which + ".pt"))
    torch.save(model.decoder.state_dict(), dest / (which + "_decoder.pt"))
    with (dest / (which + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    meta = {
        "train": names,
        "percentages": ratios,
        "draws": selections,
        "loss": {k: WEIGHTS[k] for k in losses},
        "steps": steps,
        "batch": 4,
        "lr": 0.004,
        "seed": 0,
        "bits": [10, 12, 14],
        "surface_samples": 2048,
        "params": sum(a.numel() for a in model.parameters()),
    }
    (dest / (which + ".json")).write_text(json.dumps(meta, indent=2))
