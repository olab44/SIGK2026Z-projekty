"""Porównanie modeli z QEM na tych samych znormalizowanych oryginałach."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import pandas as pd
import torch
from common.io import load_mesh, save_mesh
from common.paths import ORIGINAL_NORM, RAW
from data.decimate import decimate_mesh
from data.split import load_split

from . import adaptive
from .candidate import RATIOS, encode_mesh, inputs, load_net, topology
from .check_views import checked
from .decode import decode
from .encode import encode_graph, load_encoder
from .evaluation import evaluate, prepare_reference
from .pool import counts, features, pool
from .preserve import retry
from .similarity import choose


def _networks(run, full):
    nets = {"multi": load_net(run / "c/multi.pt")}
    if full:
        for key in ("base", "sil", "depth", "edge", "full"):
            nets[key] = load_net(run / "c" / f"{key}.pt")
        nets["b"] = load_encoder(run / "b/encoder.pt")
        for key in ("chamfer", "silhouette"):
            net = adaptive.ResidualNet()
            net.load_state_dict(
                torch.load(run / "adaptive" / f"{key}.pt", weights_only=True, map_location="cpu")
            )
            nets[key] = net.eval()
    return nets


def _grid_models(original, nets):
    pooled = pool(original)
    for key in ("chamfer", "silhouette"):
        mesh, _ = adaptive.compress(original, pooled, nets[key])
        yield "adaptive_" + key, mesh, None
    net = nets["b"]
    graph = pooled["detail"]
    feat = features(original, graph)
    stream, info = encode_graph(net, graph, feat, 10)
    yield "b", decode(stream, net.decoder), stream
    verified, _ = retry(original, net, stream, info, encode_graph)
    yield "b_checked", decode(verified, net.decoder), verified
    fixed, _ = encode_graph(net, graph, feat, 10, fixed=True)
    yield "control_b", decode(fixed, net.decoder, fixed=True), fixed


def _edge_models(original, nets, full):
    multi = nets["multi"]
    for pct in RATIOS if full else (10,):
        stream, _ = checked(original, multi, pct)
        yield f"checked_{pct}", decode(stream, multi.decoder), stream
        if full:
            graph = topology(original, pct)
            stream, info = encode_mesh(original, graph, multi, pct)
            yield f"multi_{pct}", decode(stream, multi.decoder), stream
            if pct == 10:
                fixed, _ = encode_graph(
                    multi, graph, inputs(original, graph, pct), info["bits"], fixed=True
                )
                yield "control_c", decode(fixed, multi.decoder, fixed=True), fixed
    if not full:
        return
    for protect, keys in [
        (True, ("base", "sil", "depth", "edge", "full")),
        (False, ("base", "full")),
    ]:
        graph = topology(original, 10, protect=protect)
        for key in keys:
            name = key if protect else {"base": "unprotected", "full": "plain"}[key]
            stream, _ = encode_mesh(original, graph, nets[key], 10)
            yield name + "_10", decode(stream, nets[key].decoder), stream
    stream, _, _ = choose(original, multi)
    yield "similarity_first", decode(stream, multi.decoder), stream


def _measure(name, original, folder, nets, full):
    reference = prepare_reference(original)
    cache = {}

    def record(method, path, stream=None):
        output = load_mesh(path)
        # Przy identycznej rekonstrukcji wystarczy jedno obliczenie metryk.
        raw = path.read_bytes()
        if raw not in cache:
            cache[raw] = evaluate(reference, output)
        v, e, f = counts(output)
        size = (ORIGINAL_NORM / name).stat().st_size
        return dict(
            mesh=name,
            method=method,
            vertices=v,
            edges=e,
            faces=f,
            original_faces=len(original.faces),
            original_bytes=size,
            off_bytes=len(raw),
            stream_bytes=len(stream) if stream is not None else None,
            p=100 * f / len(original.faces),
            K=size / len(raw),
            **cache[raw],
        )

    # Metoda odniesienia korzysta z osobnego pliku i nie zasila sieci.
    for pct in RATIOS if full else (10,):
        method = f"qem_{pct}"
        path = folder / method / name
        path.parent.mkdir(parents=True, exist_ok=True)
        decimate_mesh(RAW / name, path, ratio=pct / 100, normalize=True)
        yield record(method, path)

    def reconstructions():
        yield from _edge_models(original, nets, full)
        if full:
            yield from _grid_models(original, nets)

    for method, mesh, stream in reconstructions():
        path = folder / method / name
        save_mesh(mesh, path)
        if stream is not None:
            path.with_suffix(".nmc").write_bytes(stream)
        yield record(method, path, stream)


@torch.no_grad()
def _one_mesh(name, run, folder, full):
    torch.set_num_threads(1)
    original = load_mesh(ORIGINAL_NORM / name)
    return list(_measure(name, original, folder, _networks(run, full), full))


def compare(run, full=False, workers=1):
    """Zapisz wyniki testowe dla C i QEM przy 10% lub dla wszystkich 26 ustawień."""
    folder = run / ("test_all" if full else "test_10")
    names = load_split()["test"]
    score = partial(_one_mesh, run=run, folder=folder, full=full)
    if workers == 1:
        batches = [score(name) for name in names]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            batches = list(pool.map(score, names))
    rows = [row for batch in batches for row in batch]
    results = pd.DataFrame(rows)
    results.to_csv(folder / "per_mesh.csv", index=False)
    grouped = results.groupby("method", sort=False)
    totals = grouped[["original_faces", "faces", "original_bytes", "off_bytes"]].sum()
    summary = grouped[["chamfer", "d1", "rmse_deg", "iou_pct"]].mean()
    summary.insert(0, "K", totals.original_bytes / totals.off_bytes)
    summary.insert(0, "p", 100 * totals.faces / totals.original_faces)
    summary.to_csv(folder / "summary.csv")
    return summary
