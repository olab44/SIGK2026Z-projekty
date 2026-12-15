"""Dane do uczenia modeli adaptacyjnych, B i C. QEM jest niezależnym punktem odniesienia."""

from datetime import datetime
from functools import lru_cache

from common.io import load_mesh, save_mesh
from common.paths import ORIGINAL_NORM, RAW, ROOT
from data.normalize import normalize_mesh
from data.split import check_split, load_split

from .pool import pool


def prepare():
    """Użyj lokalnych oryginałów lub pobierz wersję ModelNet10_small przypiętą w repozytorium."""
    split = load_split()
    files = split["train"] + split["test"]
    check_split(split, files)
    if any(not (RAW / name).is_file() for name in files):
        from data.download import main as download

        download()
    for name in files:
        dest = ORIGINAL_NORM / name
        if not dest.is_file():
            save_mesh(normalize_mesh(load_mesh(RAW / name)), dest)
    return split


def new_run():
    """Wszystkie pliki jednego uruchomienia pozostają w ignorowanym katalogu checkpoints."""
    dest = ROOT / "checkpoints" / "kompresja" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    return dest


def source(name):
    return load_mesh(ORIGINAL_NORM / name)


@lru_cache(maxsize=40)
def graphs(name):
    """Wspólne grafy modeli adaptacyjnych i B, grupowane bezpośrednio z oryginału."""
    mesh = source(name)
    return mesh, pool(mesh)
