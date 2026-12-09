"""Krok 7: kontrole jakości -> data/quality.csv (wiersz na każdą wersję każdej siatki).

Flagi liczone są na plikach używanych dalej (original_norm, decimated).
Kolumny *_before_cleaning dotyczą surowego pliku, czyli stanu przed czyszczeniem.
"""
import csv

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common.io import load_mesh
from common.paths import DATA, DECIMATED, ORIGINAL_NORM, RAW, mesh_path
from data.split import all_meshes


def count_components(mesh) -> int:
    """Komponenty spójne ze względu na wspólne wierzchołki (po krawędziach)."""
    edges = mesh.edges_unique
    n = len(mesh.vertices)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return len(np.unique(labels[mesh.faces]))


def main() -> None:
    rows = []
    for rel in all_meshes():
        raw = load_mesh(RAW / rel)
        for version, base in (("original", ORIGINAL_NORM), ("decimated", DECIMATED)):
            mesh = load_mesh(mesh_path(base, rel))
            rows.append({
                "name": rel,
                "version": version,
                "is_watertight": bool(mesh.is_watertight),
                "is_winding_consistent": bool(mesh.is_winding_consistent),
                "n_components": count_components(mesh),
                "n_degenerate": int((~mesh.nondegenerate_faces()).sum()),
                "n_degenerate_before_cleaning": int((~raw.nondegenerate_faces()).sum()),
                "n_duplicate_before_cleaning": len(raw.faces) - int(raw.unique_faces().sum()),
                "max_extent": f"{mesh.extents.max():.6f}",
                "max_extent_is_2": bool(np.isclose(mesh.extents.max(), 2.0, atol=1e-6)),
            })

    with open(DATA / "quality.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for version in ("original", "decimated"):
        sub = [r for r in rows if r["version"] == version]
        print(f"{version}: watertight {sum(r['is_watertight'] for r in sub)}/{len(sub)}, "
              f"spójna orientacja {sum(r['is_winding_consistent'] for r in sub)}/{len(sub)}, "
              f"extent=2 {sum(r['max_extent_is_2'] for r in sub)}/{len(sub)}, "
              f"ze ścianami zdegenerowanymi {sum(r['n_degenerate'] > 0 for r in sub)}, "
              f"mediana komponentów {np.median([r['n_components'] for r in sub]):.0f}")


if __name__ == "__main__":
    main()
