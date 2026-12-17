"""Retry fixed-budget simplification if the projected shape is poorly preserved."""

import numpy as np

from . import parts
from .candidate import encode_mesh, target, topology
from .decode import decode
from .details import AXES, _raster
from .pool import counts
from .preserve import overlap, views


def candidates(original, budget):
    # Reweight the three coordinate axes when ranking collapses. Restore the
    # actual scale before scoring, encoding and decoding each proposal.
    scales = np.exp(np.random.default_rng(16).uniform(-1.5, 1.5, (32, 3)))
    for scale in scales:
        tmp = original.copy()
        tmp.vertices *= scale
        trial = parts.simplify(tmp, budget)
        trial.vertices /= scale
        yield trial


def depth_maps(mesh):
    return np.stack([_raster(mesh, axes)[0] for axes in AXES[::2]])


def depth_distance(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    return np.mean(np.abs(x[valid] - y[valid])) if valid.any() else 2.0


def checked(original, model, pct=10):
    base = topology(original, pct)
    blob, info = encode_mesh(original, base, model, pct)
    first = decode(blob, model.decoder)
    ref = views(original)
    initial = overlap(ref, first)
    budget = target(original, pct)
    if initial >= 0.97 or budget > 220:
        return blob, dict(info, before=initial, after=initial, trials=0)
    truth = depth_maps(original)

    def score(mesh):
        silhouette = overlap(ref, mesh)
        d = depth_distance(truth, depth_maps(mesh))
        return silhouette - 0.45 * d, silhouette

    best, after = score(first)
    result, details = blob, info
    shortlist = []
    for proposal in candidates(original, budget):
        if not (counts(proposal) < counts(original)).all():
            continue
        if not (budget - 1 <= len(proposal.faces) <= budget):
            continue
        val, _ = score(proposal)
        shortlist.append((val, proposal))
    for _, proposal in sorted(shortlist, key=lambda item: -item[0])[:5]:
        try:
            stream, extra = encode_mesh(original, proposal, model, pct)
        except ValueError:
            continue
        mesh = decode(stream, model.decoder)
        val, iou = score(mesh)
        if val > best and len(stream) <= 1.25 * len(blob) and iou > initial:
            best, after, result, details = val, iou, stream, extra
    return result, dict(details, before=initial, after=after, trials=len(shortlist))
