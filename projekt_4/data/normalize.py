"""Krok 6: normalizacja oryginałów (bez czyszczenia) -> data/original_norm/, data/bbox_check.csv."""
import csv

import numpy as np
import trimesh

from common.io import load_mesh, save_mesh
from common.paths import DATA, DECIMATED, ORIGINAL_NORM, RAW, mesh_path
from data.split import all_meshes


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Te same dwie operacje, co w kroku 4 funkcji decimate_mesh."""
    mesh = mesh.copy()
    mesh.vertices -= mesh.bounding_box.centroid
    m = mesh.extents.max()
    if m > 0:
        mesh.vertices /= (m / 2.0)
    return mesh


def main() -> None:
    rows = []
    for rel in all_meshes():
        out = mesh_path(ORIGINAL_NORM, rel)
        save_mesh(normalize_mesh(load_mesh(RAW / rel)), out)

        orig = load_mesh(out)
        dec = load_mesh(mesh_path(DECIMATED, rel))
        diff = dec.bounds - orig.bounds  # [min|max, oś]
        row = {"name": rel}
        for i, side in enumerate(("min", "max")):
            for j, axis in enumerate("xyz"):
                row[f"d{side}_{axis}"] = f"{diff[i, j]:.6f}"
        row["max_abs_diff"] = f"{np.abs(diff).max():.6f}"
        rows.append(row)

    with open(DATA / "bbox_check.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    diffs = np.array([float(r["max_abs_diff"]) for r in rows])
    worst = rows[int(diffs.argmax())]["name"]
    print(f"{len(rows)} siatek; różnica bbox: mediana {np.median(diffs):.6f}, "
          f"max {diffs.max():.6f} ({worst}), > 0.01: {(diffs > 0.01).sum()}")


if __name__ == "__main__":
    main()
