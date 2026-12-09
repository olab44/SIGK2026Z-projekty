"""Wspólne ścieżki projektu (względem katalogu projekt_4/)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
DECIMATED = DATA / "decimated"
ORIGINAL_NORM = DATA / "original_norm"
SPLIT_JSON = DATA / "split.json"
FIGURES = ROOT / "reports" / "figures"

MESH_EXT = ".off"


def mesh_path(base: Path, rel: str) -> Path:
    """`rel` to wpis ze split.json, np. 'chair/chair_0901.off'."""
    return base / Path(rel).with_suffix(MESH_EXT)
