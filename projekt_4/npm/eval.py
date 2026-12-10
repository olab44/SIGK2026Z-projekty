"""Ewaluacja NPM: python -m npm.eval --split val --runs npm_base=runs/npm_base [npm_aux=...] [--out results]

Wiersze: orig(floor), qem10, coarse (sama gruba siatka M0), midpoint (podział środkowy bez sieci),
<label>_K{0,10,25,50,100}_b8 i _K100_b4. Stopień kompresji = plik oryginału / (plik M0 + strumień cech).
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import trimesh

import eval as E
from common.io import file_size, load_mesh
from common.paths import ORIGINAL_NORM, mesh_path
from npm.data import NPMData, assemble, collate
from npm.model import NPM
from npm.train import pick_device, reconstruct

CONFIGS = [(0.0, 8), (0.10, 8), (0.25, 8), (0.50, 8), (1.0, 8), (1.0, 4)]


def npm_row(ds, i, method, seed, mesh, extra_bytes, tag=None):
    s = ds.variants[i][0]
    rel = ds.names[i]
    op, m0 = mesh_path(ORIGINAL_NORM, rel), Path(s["path"])
    orig = ds.orig[i]
    path = E.save_out(mesh, method, seed, rel)
    stream_bytes = extra_bytes
    F0, V0 = len(s["f0"]), len(s["v0"])
    r = E.row(rel, method, seed, op, mesh, path, dict(
        ratio_file=file_size(op) / (file_size(m0) + stream_bytes),
        ratio_raw=(12 * len(orig.vertices) + 12 * len(orig.faces)) / (12 * V0 + 12 * F0 + stream_bytes),
        bytes_coarse=file_size(m0), bytes_stream=stream_bytes, F0=F0, fallback=s["fallback"]))
    return r


def run(split, runs, device):
    rows = []
    first = True
    for label, root in runs:
        for run_dir in sorted(p for p in Path(root).iterdir() if (p / "best.pt").exists()):
            ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
            cfg = ck["cfg"]
            net = NPM(cfg["c"], cfg["k"], cfg["bits"], cfg["use_conv"]).to(device)
            net.load_state_dict(ck["net"]); net.eval()
            ds = NPMData(split, cfg["r0"], (1.0,), clip_c=cfg["clip_c"])
            seed = run_dir.name
            if first:                          # baseline'y bez sieci, raz
                for i in range(len(ds)):
                    b = collate([ds.get(i, variant=0)])
                    m0 = load_mesh(ds.variants[i][0]["path"])
                    rows.append(npm_row(ds, i, "coarse(M0)", 0, m0, 0))
                    mid = (b["v0"][b["edge_pq"][:, 0]] + b["v0"][b["edge_pq"][:, 1]]) / 2
                    mm = trimesh.Trimesh(assemble(b["v0"], mid, b).numpy(), b["f1"].numpy(), process=False)
                    rows.append(npm_row(ds, i, "midpoint", 0, mm, 0))
                first = False
            for fr, bits in CONFIGS:
                for i in range(len(ds)):
                    v, f, data = reconstruct(net, ds.get(i, variant=0), fr, bits, device)
                    rows.append(npm_row(ds, i, f"{label}_K{int(fr * 100)}_b{bits}", seed,
                                        trimesh.Trimesh(v, f, process=False), len(data)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", nargs="+", required=True, help="label=katalog (podkatalogi = seedy z best.pt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.out:
        E.OUT = Path(a.out)
    device = pick_device(a.device)
    E.sanity(a.split)
    rows = E.run_orig(a.split) + E.run_qem(a.split, "qem10")
    rows += run(a.split, [tuple(r.split("=", 1)) for r in a.runs], device)
    E.write_tables(pd.DataFrame(rows), a.split)


if __name__ == "__main__":
    main()
