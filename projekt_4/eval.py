"""Ewaluacja na zbiorze testowym/walidacyjnym -> results/per_mesh.csv, table_main.md, meshes/.

python eval.py --split test --methods qem10 qem_match a:runs/a_final b:runs/b_final
  a:<dir>  = katalog z runami (podkatalogi = seedy, każdy z best.pt); b:<dir> analogicznie.
Metryki liczone względem znormalizowanego oryginału: compute_normal_error(orig_norm, comp).
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import trimesh

from common.io import file_size, load_mesh, save_mesh
from common.metrics import chamfer_eval, normal_error_abs, normal_error_seeded
from common.paths import DECIMATED, ORIGINAL_NORM, ROOT, mesh_path
from common.seed import EVAL_SEED
from data.dataset import MeshDataset, collate
from data.decimate import decimate_mesh
from data.split import load_split
from train import build_model, pick_device, predict

OUT = ROOT / "results"


def row(name, method, seed, orig_path, comp: trimesh.Trimesh, comp_path, extra=None):
    orig = load_mesh(orig_path)
    ang = normal_error_seeded(orig, comp)
    cd, cd2 = chamfer_eval(orig, comp)
    r = dict(mesh=name, method=method, seed=seed,
             F=len(comp.faces), V=len(comp.vertices),
             ratio_file=file_size(orig_path) / file_size(comp_path),
             ratio_raw=(len(orig.vertices) * 12 + len(orig.faces) * 12) /
                       (len(comp.vertices) * 12 + len(comp.faces) * 12),
             chamfer=cd, chamfer_sq=cd2, rmse_angle_deg=ang["rmse_angle_deg"],
             rmse_angle_abs_deg=normal_error_abs(orig, comp), mean_angle_deg=ang["mean_angle_deg"], max_angle_deg=ang["max_angle_deg"])
    r.update(extra or {})
    return r


def save_out(mesh, method, seed, name):
    p = OUT / "meshes" / method / (f"s{seed}" if seed is not None else "") / Path(name).with_suffix(".off")
    save_mesh(mesh, p)
    return p


def run_orig(split):
    """Wiersz referencyjny: oryginał vs oryginał (dolna granica metryki kątowej)."""
    rows = []
    for rel in load_split()[split]:
        op = mesh_path(ORIGINAL_NORM, rel)
        rows.append(row(rel, "orig(floor)", 0, op, load_mesh(op), op))
    return rows


def run_qem(split, kind):
    rows = []
    stats = pd.read_csv(ROOT / "data" / "stats.csv").set_index("name")
    for rel in load_split()[split]:
        op = mesh_path(ORIGINAL_NORM, rel)
        if kind == "qem10":
            comp_path = mesh_path(DECIMATED, rel)
            comp = load_mesh(comp_path)
            save_out(comp, "qem10", None, rel)
        else:  # qem_match: te same F co Model A (poziom podawany jako qem_match320 itp.)
            F_A = int(kind.replace("qem_match", "") or 320)
            F_orig = int(stats.loc[rel, "F_orig"])
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td) / "m.off"
                try:
                    comp = decimate_mesh(mesh_path(ORIGINAL_NORM.parent / "raw", rel),
                                         tp, ratio=min(0.95, F_A / F_orig))
                except ValueError:
                    continue
            comp_path = save_out(comp, kind, None, rel)
        rows.append(row(rel, kind, 0, op, comp, comp_path))
    return rows


def run_net(split, kind, root, device):
    rows = []
    runs = sorted(p for p in Path(root).iterdir() if (p / "best.pt").exists())
    for run in runs:
        seed = run.name
        ck = torch.load(run / "best.pt", map_location=device)
        cfg = ck["cfg"]
        net = build_model(kind, cfg).to(device)
        net.load_state_dict(ck["net"]); net.eval()
        from train import make_ds
        ds = make_ds(cfg, split, kind, False)
        for i, rel in enumerate(ds.names):
            s = collate([ds[i]])
            x = s["points"]
            extra = {}
            if kind == "a":
                data = net.compress(x.to(device))
                v, f = net.decompress(data, device)
                v, f = v.cpu().numpy(), f.cpu().numpy()
                orig_f = mesh_path(ORIGINAL_NORM, rel)
                extra = dict(payload_bytes=len(data),
                             ratio_payload=file_size(orig_f) / len(data),
                             decoder_bytes=net.decoder_bytes())
            else:
                v, f = predict("b", net, s, device)
            comp = trimesh.Trimesh(v, f, process=False)
            method = f"model_{kind}"
            p = save_out(comp, method, seed, rel)
            rows.append(row(rel, method, seed, mesh_path(ORIGINAL_NORM, rel), comp, p, extra))
            if kind == "a":
                rows[-1]["ratio_payload_amort"] = rows[-1]["ratio_payload"] and (
                    file_size(mesh_path(ORIGINAL_NORM, rel)) /
                    (len(data) + net.decoder_bytes() / len(ds)))
    return rows


def sanity(split):
    """Oryginał vs oryginał ~0 + asymetria compute_normal_error."""
    rel = load_split()[split][0]
    o = load_mesh(mesh_path(ORIGINAL_NORM, rel))
    d = load_mesh(mesh_path(DECIMATED, rel))
    a = normal_error_seeded(o, o)["rmse_angle_deg"]
    cd = chamfer_eval(o, o)[0]
    fwd = normal_error_seeded(o, d)["rmse_angle_deg"]
    rev = normal_error_seeded(d, o)["rmse_angle_deg"]
    print(f"sanity: orig-vs-orig RMSE {a:.4f}°, Chamfer {cd:.5f}; asymetria: (orig,dec)={fwd:.2f}° (dec,orig)={rev:.2f}°")


def write_tables(df, split):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "per_mesh.csv", index=False)
    cols = ["ratio_file", "chamfer", "chamfer_sq", "rmse_angle_deg", "rmse_angle_abs_deg"]
    g = df.groupby(["method", "mesh"])[cols].mean().reset_index()  # średnia po seedach
    lines = ["| Siatka | Metoda | St. kompresji | Chamfer | Chamfer² | Kątowe RMSE [°] | RMSE \\|cos\\| [°] (pomocn.) |", "|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        lines.append(f"| {r.mesh} | {r.method} | {r.ratio_file:.2f} | {r.chamfer:.4f} | {r.chamfer_sq:.5f} | {r.rmse_angle_deg:.2f} | {r.rmse_angle_abs_deg:.2f} |")
    for m, gm in g.groupby("method"):
        lines.append(f"| **średnia** | {m} | {gm.ratio_file.mean():.2f} | {gm.chamfer.mean():.4f} | {gm.chamfer_sq.mean():.5f} | {gm.rmse_angle_deg.mean():.2f} | {gm.rmse_angle_abs_deg.mean():.2f} |")
    (OUT / "table_main.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-8:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="+", default=["qem10"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    sanity(args.split)
    rows = []
    for m in args.methods:
        if m == "orig":
            rows += run_orig(args.split)
        elif m.startswith("qem"):
            rows += run_qem(args.split, m)
        else:
            kind, root = m.split(":")
            rows += run_net(args.split, kind, root, device)
    write_tables(pd.DataFrame(rows), args.split)


if __name__ == "__main__":
    main()
