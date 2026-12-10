"""python -m npm.train --config configs/npm_base.yaml --seed 0 --out runs/npm_base/0 [--only i]

Faza strojenia: --train_split train_core --eval_split val (checkpoint wg val).
Finał: --train_split train --eval_split test --no_select (ostatni checkpoint).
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

from common.io import load_mesh
from common.metrics import chamfer_eval, normal_error_abs
from common.paths import DECIMATED, ROOT, mesh_path
from common.seed import set_seed
from npm import codec
from npm.data import NPMData, assemble, collate, to_device
from npm.losses import npm_loss
from npm.model import NPM, budget

DEFAULTS = dict(
    steps=10000, batch=4, lr=1e-3, val_every=500, lambda_angle=0.01,
    r0=0.025, mults=[0.8, 1.0, 1.2], clip_c=1.0, c=64, k=8, bits=8, use_conv=True,
    alpha=1.0, beta=0.1, aux_cd=0.0, aux_n=0.0,
    fracs=[0.0, 0.1, 0.25, 0.5, 1.0], p_quant=0.5,
)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def reconstruct(net, sample, frac, bits, device, use_codec=True):
    """Dla jednej siatki: (V1 (n,3), F1, strumień bajtów). Dekoder dostaje cechy odczytane ze strumienia."""
    net.eval()
    b = to_device(collate([sample]), device)
    f0 = net.encode(b)
    data = codec.encode_features(f0.cpu().numpy(), frac, bits)
    f0_hat = torch.from_numpy(codec.decode_features(data, len(f0), net.k)).to(device) if use_codec else f0
    new = net.decode(b, f0_hat)
    v1 = assemble(b["v0"], new, b)
    return v1.cpu().numpy(), b["f1"].cpu().numpy(), data


def evaluate(net, ds, device, bits, fracs=(1.0, 0.0), n_eval=4000):
    """Średnie Chamfer (nieskwadratowy) po siatkach dla każdej frakcji; kąt |cos| tylko dla fracs[0]."""
    res = {}
    for fr in fracs:
        cds, angs = [], []
        for i in range(len(ds)):
            v, f, _ = reconstruct(net, ds.get(i, variant=0), fr, bits, device)
            m = trimesh.Trimesh(v, f, process=False)
            cds.append(chamfer_eval(ds.orig[i], m, n=n_eval)[0])
            if fr == fracs[0]:
                angs.append(normal_error_abs(ds.orig[i], m, num_samples=n_eval))
        res[fr] = (float(np.mean(cds)), float(np.mean(angs)) if angs else float("nan"))
    net.train()
    return res


def baselines(ds, device, n_eval=4000):
    """Val: gruba siatka M0, podział środkowy bez sieci, QEM-10%."""
    out = {"coarse": [], "midpoint": [], "oracle": [], "qem10": []}
    for i in range(len(ds)):
        s = ds.get(i, variant=0)
        out["coarse"].append(chamfer_eval(ds.orig[i], load_mesh(s["path"]), n=n_eval)[0])
        b = collate([s])
        mid = (b["v0"][b["edge_pq"][:, 0]] + b["v0"][b["edge_pq"][:, 1]]) / 2
        v1 = assemble(b["v0"], mid, b).numpy()
        out["midpoint"].append(chamfer_eval(ds.orig[i], trimesh.Trimesh(v1, b["f1"].numpy(), process=False), n=n_eval)[0])
        v1t = assemble(b["v0"], b["target"], b).numpy()   # górna granica: idealne nowe wierzchołki
        out["oracle"].append(chamfer_eval(ds.orig[i], trimesh.Trimesh(v1t, b["f1"].numpy(), process=False), n=n_eval)[0])
        out["qem10"].append(chamfer_eval(ds.orig[i], load_mesh(mesh_path(DECIMATED, ds.names[i])), n=n_eval)[0])
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train_split", default="train_core")
    ap.add_argument("--eval_split", default="val")
    ap.add_argument("--no_select", action="store_true")
    ap.add_argument("--only", type=int, default=None, help="overfit: tylko i-ta siatka z train_split")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    if args.config:
        cfg.update(yaml.safe_load(open(args.config)) or {})
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    if args.eval_split == "test" and not args.no_select:
        raise SystemExit("Na teście nie wolno wybierać checkpointu: użyj --no_select")
    out = Path(args.out or ROOT / "runs" / "npm_default" / str(args.seed))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, seed=args.seed, train_split=args.train_split,
        eval_split=args.eval_split, torch=torch.__version__, trimesh=trimesh.__version__,
        python=platform.python_version()), indent=1))

    set_seed(args.seed)
    device = pick_device(args.device)
    from data.split import load_split
    only = [load_split()[args.train_split][args.only]] if args.only is not None else None
    train = NPMData(args.train_split, cfg["r0"], tuple(cfg["mults"]) if only is None else (1.0,), names=only,
                    augment=only is None, clip_c=cfg["clip_c"], seed=args.seed)
    val = NPMData(args.eval_split, cfg["r0"], (1.0,), names=only, clip_c=cfg["clip_c"]) \
        if only is not None else NPMData(args.eval_split, cfg["r0"], (1.0,), clip_c=cfg["clip_c"])
    nclip = sum(v[0]["n_clipped"] for v in train.variants)
    fb = [v[0]["name"] for v in train.variants + val.variants if v[0]["fallback"]]
    print(f"[NPM] cele obcięte: {nclip}; fallback ratio 0.10: {fb}", flush=True)
    base = baselines(val, device)
    print(f"[NPM] baseline {args.eval_split}: Chamfer coarse(M0) {base['coarse']:.4f}, podział środkowy "
          f"{base['midpoint']:.4f}, ORACLE (idealne V1) {base['oracle']:.4f}, QEM-10% {base['qem10']:.4f}", flush=True)

    net = NPM(cfg["c"], cfg["k"], cfg["bits"], cfg["use_conv"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])
    step, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
    new_log = not (out / "log.csv").exists()
    logf = open(out / "log.csv", "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "corr", "jac", "sp", "aux_cd", "aux_n", "val_cd_full", "val_cd_zero",
                      "val_angle_abs", "crit"])
    rng = np.random.default_rng(args.seed + 1000 + step)
    net.train()
    t0 = time.time()
    while step < cfg["steps"]:
        idx = rng.choice(len(train), cfg["batch"], replace=len(train) < cfg["batch"])
        b = to_device(collate([train.get(int(i)) for i in idx]), device)
        f0 = net.encode(b)
        fr = [float(rng.choice(cfg["fracs"])) for _ in range(b["n"])]
        f0_used = budget(f0, b["f0_ptr"], fr, cfg["bits"], quant=bool(rng.random() < cfg["p_quant"]))
        loss, parts = npm_loss(b, net.decode(b, f0_used), f0, cfg)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        row = [step, float(loss.detach()), parts["corr"], parts["jac"], parts["sp"],
               parts.get("aux_cd", ""), parts.get("aux_n", ""), "", "", "", ""]
        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            r = evaluate(net, val, device, cfg["bits"])
            cd1, ang = r[1.0]
            crit = cd1 + cfg["lambda_angle"] * ang
            row[-4:] = [cd1, r[0.0][0], ang, crit]
            print(f"[{step}] loss {float(loss.detach()):.4f} corr {parts['corr']:.4f} jac {parts['jac']:.3f} "
                  f"| val CD K=100% {cd1:.4f} K=0 {r[0.0][0]:.4f} (M0 {base['coarse']:.4f}, mid {base['midpoint']:.4f}, "
                  f"QEM10 {base['qem10']:.4f}) |cos|-ang {ang:.1f} ({time.time() - t0:.0f}s)", flush=True)
            if crit < best and not args.no_select:
                best = crit
                torch.save({"net": net.state_dict(), "cfg": cfg, "step": step}, out / "best.pt")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "best": best}, out / "last.pt")
        log.writerow(row); logf.flush()
    torch.save({"net": net.state_dict(), "cfg": cfg, "step": step}, out / "final.pt")
    if args.no_select or not (out / "best.pt").exists():
        torch.save(torch.load(out / "final.pt", map_location="cpu"), out / "best.pt")


if __name__ == "__main__":
    main()
