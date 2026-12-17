"""Krok 8 (E0): statystyki zbioru -> data/stats.csv i wykresy w reports/figures/.

bytes_orig / bytes_dec to pliki zapisane tym samym eksporterem (original_norm, decimated),
więc ratio_file_dec nie zależy od formatowania liczb. bytes_raw to rozmiar pliku
pobranego ze zbioru (niescalone wierzchołki, inne formatowanie).
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.io import file_size, load_mesh, raw_size
from common.paths import DATA, DECIMATED, FIGURES, ORIGINAL_NORM, RAW, mesh_path
from data.split import all_meshes, load_split, parse_name

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def count_clean_faces(path) -> int:
    """Liczba ścian po czyszczeniu z decimate_mesh (od niej liczony jest cel 10%)."""
    mesh = load_mesh(path)
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    return len(mesh.faces)


def collect() -> list[dict]:
    test = set(load_split()["test"])
    rows = []
    for rel in all_meshes():
        orig_path, dec_path = mesh_path(ORIGINAL_NORM, rel), mesh_path(DECIMATED, rel)
        orig, dec = load_mesh(orig_path), load_mesh(dec_path)
        rows.append({
            "name": rel,
            "class": parse_name(rel)[0],
            "split": "test" if rel in test else "train",
            "V_orig": len(orig.vertices), "F_orig": len(orig.faces),
            "F_clean": count_clean_faces(RAW / rel),
            "V_dec": len(dec.vertices), "F_dec": len(dec.faces),
            "face_ratio": round(len(dec.faces) / len(orig.faces), 6),
            "bytes_raw": file_size(RAW / rel),
            "bytes_orig": file_size(orig_path),
            "bytes_dec": file_size(dec_path),
            "ratio_file_dec": round(file_size(orig_path) / file_size(dec_path), 4),
            "ratio_file_dec_vs_raw": round(file_size(RAW / rel) / file_size(dec_path), 4),
            "raw_orig": raw_size(orig), "raw_dec": raw_size(dec),
        })
    return rows


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_face_histograms(rows: list[dict]) -> None:
    classes = sorted({r["class"] for r in rows})
    all_f = [r[k] for r in rows for k in ("F_orig", "F_dec")]
    bins = np.logspace(np.log10(min(all_f) * 0.9), np.log10(max(all_f) * 1.1), 10)
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, cls in zip(axes.flat, classes):
        # słupki obok siebie, żeby żadna seria nie zasłaniała drugiej
        ax.hist([[r[key] for r in rows if r["class"] == cls] for key in ("F_orig", "F_dec")],
                bins=bins, color=[BLUE, ORANGE], label=["oryginał", "po decymacji"])
        ax.set_xscale("log")
        ax.set_title(cls, fontsize=10, color=INK)
        style(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=9)
    fig.suptitle("Liczba ścian na klasę (5 siatek w klasie)", x=0.01, ha="left", color=INK)
    fig.supxlabel("liczba ścian (skala log)", fontsize=9, color=MUTED)
    fig.supylabel("liczba siatek", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES / "faces_hist.png", dpi=150)
    plt.close(fig)


def plot_face_ratio(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["class"], parse_name(r["name"])[1]))
    # odstęp między klasami
    x = np.arange(len(rows)) + np.arange(len(rows)) // 5
    fig, ax = plt.subplots(figsize=(13, 4.6), facecolor=SURFACE)
    for split, color, label in (("train", BLUE, "train"), ("test", ORANGE, "test")):
        idx = [i for i, r in enumerate(rows) if r["split"] == split]
        ax.bar(x[idx], [rows[i]["face_ratio"] for i in idx], width=0.8, color=color, label=label)
    ax.axhline(0.10, color=MUTED, linewidth=1, linestyle="--", label="cel 0,10")
    ax.set_xticks(x, [r["name"].split("/")[1].removesuffix(".off") for r in rows],
                  rotation=90, fontsize=7)
    style(ax)
    ax.set_title("Rzeczywisty stosunek liczby ścian F_dec / F_orig", loc="left", color=INK)
    ax.legend(frameon=False, ncols=3, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(FIGURES / "face_ratio.png", dpi=150)
    plt.close(fig)


def main() -> None:
    rows = collect()
    assert len(rows) == 50
    with open(DATA / "stats.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_face_histograms(rows)
    plot_face_ratio(rows)

    for key in ("F_orig", "F_dec", "face_ratio", "ratio_file_dec", "ratio_file_dec_vs_raw"):
        for split in ("train", "test"):
            values = np.array([r[key] for r in rows if r["split"] == split])
            print(f"{key:22s} {split:5s} min {values.min():10.3f}  mediana {np.median(values):10.3f}  "
                  f"max {values.max():10.3f}")


if __name__ == "__main__":
    main()
