"""Trening: python train.py --model a|b --config configs/a_base.yaml --seed 0 [--out runs/x/0]

Fazy (plan 5.3): --train_split train_core --eval_split val (strojenie, wybór checkpointu po val);
                 --train_split train --eval_split test --no_select (finał, ostatni checkpoint).
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml
from torch.utils.data import DataLoader

from common.metrics import chamfer_eval, normal_error_seeded
from common.paths import DECIMATED, ROOT
from common.seed import set_seed
from data.dataset import MeshDataset, collate
from losses import mesh_loss
from models.model_a import AutoencoderA
from models.model_b import RefinerB

DEFAULTS = dict(
    steps=20000, batch=8, lr=1e-3, val_every=500, lambda_angle=0.01,
    d=64, bits=8, level=2, encoder="dgcnn", graph_blocks=3, k=20, p_quant=0.5,
    hidden=128, layers=6, alpha=0.5, ratio=0.10,
    w=dict(cd=1.0, n=0.1, edge=0.01, lap=0.1, disp=0.01),
    n_points=2048, n_gt=4096, n_samples=2048, signed_normals=False,  # 12/50 oryginałów ma niespójną orientację -> |cos| (plan, sekcja 1 pkt 3)
   
    cd_l1=False, augment=True, flip_axes=[0, 1], scale_range=[0.9, 1.1], reflect=True,
)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(model, cfg):
    if model == "a":
        return AutoencoderA(cfg["d"], cfg["bits"], cfg["level"], cfg["encoder"],
                            cfg["graph_blocks"], cfg["k"], cfg["p_quant"])
    return RefinerB(cfg["hidden"], cfg["layers"], cfg["alpha"])


def decimated_dir(cfg):
    r = cfg["ratio"]
    return DECIMATED if abs(r - 0.10) < 1e-9 else DECIMATED.parent / f"decimated_r{r:.2f}"


def make_ds(cfg, split, model, augment, only=None, names_from=None):
    names = None
    if only is not None:
        from data.split import load_split
        names = [load_split()[names_from or split][only]]
    return MeshDataset(split, names=names, n_points=cfg["n_points"], augment=augment,
                       flip_axes=tuple(cfg["flip_axes"]), scale_range=tuple(cfg["scale_range"]),
                       n_gt=cfg["n_gt"], with_graph=(model == "b"),
                       decimated_dir=decimated_dir(cfg))


@torch.no_grad()
def predict(model_kind, net, sample, device, use_codec=True):
    """Zwraca (verts, faces) numpy dla JEDNEJ próbki (batch rozmiaru 1 z collate)."""
    if model_kind == "a":
        x = sample["points"].to(device)
        if use_codec:
            verts, faces = net.decompress(net.compress(x), device)
        else:
            verts, faces = net.decoder(net.encoder(x))[0], net.decoder.faces
    else:
        v, _ = net(sample["verts"].to(device), sample["vert_normals"].to(device),
                   sample["edge_index"].to(device))
        verts, faces = v, sample["faces"].to(device)
    return verts.cpu().numpy(), faces.cpu().numpy()


def evaluate(model_kind, net, ds, device, n_eval=4000):
    """Chamfer (nieskwadratowy) i kątowe RMSE na zbiorze, z prawdziwą kwantyzacją dla A."""
    net.eval()
    cds, angs = [], []
    for i in range(len(ds)):
        s = collate([ds[i]])
        v, f = predict(model_kind, net, s, device)
        pred = trimesh.Trimesh(v, f, process=False)
        gt = ds.gt_meshes[i]
        cds.append(chamfer_eval(gt, pred, n=n_eval)[0])
        angs.append(normal_error_seeded(gt, pred, num_samples=n_eval)["rmse_angle_deg"])
    net.train()
    return float(np.mean(cds)), float(np.mean(angs))


def train_loss(model_kind, net, batch, cfg, device):
    w = cfg["w"]
    tot, comps = 0.0, {}
    B = batch["gt_points"].shape[0]
    gp, gn = batch["gt_points"].to(device), batch["gt_normals"].to(device)
    if model_kind == "a":
        verts, _ = net(batch["points"].to(device))
        faces, ei = net.decoder.faces, net.decoder.edge_index
        for b in range(B):
            l, c = mesh_loss(verts[b], faces, ei, gp[b], gn[b], w, cfg["n_samples"], cfg["signed_normals"], cd_l1=cfg["cd_l1"])
            tot = tot + l / B
            for k, v in c.items():
                comps[k] = comps.get(k, 0) + v / B
    else:
        v_all, delta = net(batch["verts"].to(device), batch["vert_normals"].to(device),
                           batch["edge_index"].to(device))
        faces, ei, bi = batch["faces"].to(device), batch["edge_index"].to(device), batch["batch_index"].to(device)
        # per siatka: wycinamy wierzchołki; indeksy ścian/krawędzi są globalne -> przesunięcie
        for b in range(B):
            idx = (bi == b).nonzero().squeeze(1)
            lo = int(idx[0])
            fmask = (faces[:, 0] >= lo) & (faces[:, 0] < lo + len(idx))
            emask = (ei[0] >= lo) & (ei[0] < lo + len(idx))
            l, c = mesh_loss(v_all[idx], faces[fmask] - lo, ei[:, emask] - lo, gp[b], gn[b], w,
                             cfg["n_samples"], cfg["signed_normals"], delta=delta[idx], cd_l1=cfg["cd_l1"])
            tot = tot + l / B
            for k, v in c.items():
                comps[k] = comps.get(k, 0) + v / B
    return tot, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["a", "b"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train_split", default="train_core")
    ap.add_argument("--eval_split", default="val")
    ap.add_argument("--no_select", action="store_true", help="ostatni checkpoint zamiast najlepszego na eval_split")
    ap.add_argument("--only", type=int, default=None, help="tylko i-ta siatka z train_split (overfit, M4)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[], help="nadpisania key=value (JSON)")
    args = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    if args.model == "b":
        cfg.update(lr=5e-4, batch=4)
    if args.config:
        user = yaml.safe_load(open(args.config)) or {}
        w = user.pop("w", {})
        cfg.update(user)
        cfg["w"].update(w)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    if args.eval_split == "test" and not args.no_select:
        raise SystemExit("Na teście nie wolno wybierać checkpointu: użyj --no_select")
    out = Path(args.out or ROOT / "runs" / f"{args.model}_default" / str(args.seed))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        dict(cfg, model=args.model, seed=args.seed, train_split=args.train_split,
             eval_split=args.eval_split, torch=torch.__version__, trimesh=trimesh.__version__,
             python=platform.python_version()), indent=1))

    set_seed(args.seed)
    device = pick_device(args.device)
    net = build_model(args.model, cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])
    ds = make_ds(cfg, args.train_split, args.model, cfg["augment"], only=args.only)
    dl_val_ds = make_ds(cfg, "val", args.model, False, only=args.only, names_from=args.train_split) \
        if args.only is not None else make_ds(cfg, args.eval_split, args.model, False)
    loader = DataLoader(ds, batch_size=cfg["batch"], shuffle=True, drop_last=False,
                        collate_fn=collate, num_workers=0)
    step, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"wznowiono od kroku {step}")
    log_new = not (out / "log.csv").exists()
    logf = open(out / "log.csv", "a", newline="")
    log = csv.writer(logf)
    if log_new:
        log.writerow(["step", "loss", "cd", "n", "edge", "lap", "disp", "val_chamfer", "val_angle", "crit"])

    net.train()
    t0 = time.time()
    while step < cfg["steps"]:
        for batch in loader:
            loss, comps = train_loss(args.model, net, batch, cfg, device)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            row = [step, float(loss.detach()), comps["cd"], comps["n"], comps["edge"], comps["lap"], comps["disp"], "", "", ""]
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                cd, ang = evaluate(args.model, net, dl_val_ds, device)
                crit = cd + cfg["lambda_angle"] * ang
                row[-3:] = [cd, ang, crit]
                print(f"[{step}] loss {float(loss):.4f} val CD {cd:.4f} ang {ang:.1f} crit {crit:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                if crit < best and not args.no_select:
                    best = crit
                    torch.save({"net": net.state_dict(), "cfg": cfg, "model": args.model, "step": step}, out / "best.pt")
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "best": best}, out / "last.pt")
            log.writerow(row); logf.flush()
            if step >= cfg["steps"]:
                break
    torch.save({"net": net.state_dict(), "cfg": cfg, "model": args.model, "step": step}, out / "final.pt")
    if args.no_select or not (out / "best.pt").exists():
        torch.save(torch.load(out / "final.pt", map_location="cpu"), out / "best.pt")


if __name__ == "__main__":
    main()
