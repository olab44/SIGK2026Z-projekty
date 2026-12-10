"""Wizualizacje bez OpenGL (matplotlib).

python viz.py compare   # siatki: oryginał | metody z results/meshes/ (10 siatek testowych)
python viz.py curves runs/a_base/0 runs/b_base/0   # krzywe uczenia
python viz.py bars      # słupki metryk per metoda z results/per_mesh.csv
python viz.py rd        # rate-distortion (stopień kompresji vs Chamfer / kąt)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import cKDTree

from common.io import load_mesh
from common.paths import FIGURES, ORIGINAL_NORM, ROOT, mesh_path
from data.split import load_split
import os
SPLIT = os.environ.get("SPLIT", "test")

RES = ROOT / "results"


def draw(ax, mesh, title="", colors=None, elev=25, azim=-60):
    tri = mesh.vertices[mesh.faces]
    # oś z = pion w ModelNet; matplotlib też ma z do góry
    pc = Poly3DCollection(tri, linewidths=0.15, edgecolors="k")
    pc.set_facecolor(colors if colors is not None else "#9ecae1")
    ax.add_collection3d(pc)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim); ax.set_axis_off()
    ax.set_title(title, fontsize=7)


def error_colors(mesh, orig, vmax):
    pts, _ = trimesh.sample.sample_surface(orig, 20000, seed=np.random.default_rng(0))
    d, _ = cKDTree(pts).query(mesh.triangles_center)
    return plt.cm.viridis(Normalize(0, vmax)(d)), d


def compare(methods=None):
    methods = methods or sorted(p.name for p in (RES / "meshes").iterdir() if p.is_dir())
    names = load_split()[SPLIT]
    fig = plt.figure(figsize=(2.2 * (1 + len(methods)), 2.2 * len(names)))
    for r, rel in enumerate(names):
        orig = load_mesh(mesh_path(ORIGINAL_NORM, rel))
        ax = fig.add_subplot(len(names), 1 + len(methods), r * (1 + len(methods)) + 1, projection="3d")
        draw(ax, orig, f"{Path(rel).stem}\noryginał F={len(orig.faces)}")
        for c, m in enumerate(methods):
            base = RES / "meshes" / m
            p = base / Path(rel).with_suffix(".off")
            if not p.exists():  # modele sieciowe: podkatalog seeda
                cand = sorted(base.glob(f"*/{Path(rel).with_suffix('.off')}"))
                p = cand[0] if cand else p
            ax = fig.add_subplot(len(names), 1 + len(methods), r * (1 + len(methods)) + c + 2, projection="3d")
            if p.exists():
                mesh = load_mesh(p)
                draw(ax, mesh, f"{m} F={len(mesh.faces)}")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIGURES / "compare.png", dpi=110); print("compare.png")


def error_maps(methods=None):
    methods = methods or sorted(p.name for p in (RES / "meshes").iterdir() if p.is_dir())
    names = load_split()[SPLIT]
    fig = plt.figure(figsize=(2.2 * len(methods), 2.2 * len(names)))
    for r, rel in enumerate(names):
        orig = load_mesh(mesh_path(ORIGINAL_NORM, rel))
        meshes = []
        for m in methods:
            base = RES / "meshes" / m
            p = base / Path(rel).with_suffix(".off")
            if not p.exists():
                cand = sorted(base.glob(f"*/{Path(rel).with_suffix('.off')}"))
                p = cand[0] if cand else p
            meshes.append(load_mesh(p) if p.exists() else None)
        ds = [error_colors(m, orig, 1.0)[1] for m in meshes if m is not None]
        vmax = max(np.percentile(d, 95) for d in ds) or 0.1   # wspólna skala w wierszu
        for c, (m, mesh) in enumerate(zip(methods, meshes)):
            if mesh is None:
                continue
            ax = fig.add_subplot(len(names), len(methods), r * len(methods) + c + 1, projection="3d")
            draw(ax, mesh, f"{Path(rel).stem} {m}\nskala 0–{vmax:.3f}", colors=error_colors(mesh, orig, vmax)[0])
    fig.tight_layout(); fig.savefig(FIGURES / "error_maps.png", dpi=110); print("error_maps.png")


def curves(run_dirs):
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.5))
    for rd in run_dirs:
        df = pd.read_csv(Path(rd) / "log.csv")
        lab = "/".join(Path(rd).parts[-2:])
        axs[0].plot(df.step, df.loss.rolling(50, min_periods=1).mean(), label=lab)
        v = df.dropna(subset=["val_chamfer"])
        axs[1].plot(v.step, v.val_chamfer, label=lab); axs[2].plot(v.step, v.val_angle, label=lab)
    for a, t in zip(axs, ["strata treningowa (wygładzona)", "Chamfer val", "kątowe RMSE val [°]"]):
        a.set_title(t); a.set_xlabel("krok"); a.set_yscale("log" if a is axs[0] else "linear")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "curves.png", dpi=120); print("curves.png")


def bars():
    df = pd.read_csv(RES / "per_mesh.csv")
    g = df.groupby("method")[["ratio_file", "chamfer", "rmse_angle_deg", "rmse_angle_abs_deg"]].mean()
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    for a, c in zip(axs, g.columns):
        g[c].plot.bar(ax=a, color="#4c78a8"); a.set_title(c); a.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(FIGURES / "bars.png", dpi=120); print("bars.png")


def rd():
    df = pd.read_csv(RES / "per_mesh.csv")
    g = df.groupby("method")[["ratio_file", "chamfer", "rmse_angle_abs_deg"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    for a, c in zip(axs, ["chamfer", "rmse_angle_abs_deg"]):
        a.scatter(g.ratio_file, g[c])
        for m, r in g.iterrows():
            a.annotate(m, (r.ratio_file, r[c]), fontsize=7)
        a.set_xscale("log"); a.set_xlabel("stopień kompresji (plik)"); a.set_ylabel(c)
    fig.tight_layout(); fig.savefig(FIGURES / "rate_distortion.png", dpi=120); print("rate_distortion.png")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["compare"]
    {"compare": lambda: compare(rest or None), "errors": lambda: error_maps(rest or None),
     "curves": lambda: curves(rest), "bars": bars, "rd": rd}[cmd]()
