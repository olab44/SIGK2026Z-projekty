"""Select the smallest C reconstruction close to the best measured view score."""

import torch

from .candidate import RATIOS, encode_mesh, topology
from .check_views import checked, depth_distance, depth_maps
from .decode import decode
from .pool import counts
from .preserve import overlap, views

# Same ranking function as the existing view check. Take the smallest output
# within half a point on the 0–100 comparison scale of this encoder score.
MARGIN = 0.005


@torch.no_grad()
def choose(original, model):
    ref = views(original)
    truth = depth_maps(original)
    candidates = []
    for pct in RATIOS:
        if pct == 10:
            key = "checked_10"
            blob, _ = checked(original, model, pct)
        else:
            key = "multi_" + str(pct)
            reduced = topology(original, pct)
            blob, _ = encode_mesh(original, reduced, model, pct)
        mesh = decode(blob, model.decoder)
        if not (counts(mesh) < counts(original)).all():
            continue
        iou = overlap(ref, mesh)
        d = depth_distance(truth, depth_maps(mesh))
        score = iou - 0.45 * d
        row = {
            "candidate": key,
            "faces": len(mesh.faces),
            "stream_bytes": len(blob),
            "sender_iou": iou,
            "sender_depth": d,
            "sender_score": score,
        }
        candidates.append((row, blob))
    if not candidates:
        raise ValueError("No reduced mesh satisfies all three count limits")
    best = max(row["sender_score"] for row, _ in candidates)
    for row, _ in candidates:
        row["within_tolerance"] = row["sender_score"] >= best - MARGIN
    row, blob = min(
        (pair for pair in candidates if pair[0]["within_tolerance"]),
        key=lambda p: (p[0]["faces"], p[0]["stream_bytes"], -p[0]["sender_score"]),
    )
    for other, _ in candidates:
        other["selected"] = other is row
    return blob, row, [r for r, _ in candidates]
