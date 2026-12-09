"""Krok 3: deterministyczny podział train/test (+ train_core/val) -> data/split.json."""
import json
import re
from collections import defaultdict

from common.paths import RAW, SPLIT_JSON

NAME_RE = re.compile(r"^(?P<cls>.+)_(?P<num>\d+)\.off$")


def parse_name(rel: str) -> tuple[str, int]:
    """'night_stand/night_stand_0229.off' -> ('night_stand', 229)."""
    folder, filename = rel.split("/")
    match = NAME_RE.match(filename)
    if match is None or match["cls"] != folder:
        raise ValueError(f"Nieoczekiwana nazwa pliku: {rel}")
    return folder, int(match["num"])


def make_split(files: list[str]) -> dict[str, list[str]]:
    by_class = defaultdict(list)
    for rel in files:
        by_class[parse_name(rel)[0]].append(rel)

    split = {"train": [], "train_core": [], "val": [], "test": []}
    for cls in sorted(by_class):
        ordered = sorted(by_class[cls], key=lambda r: parse_name(r)[1])
        assert len(ordered) == 5, f"{cls}: {len(ordered)} plików zamiast 5"
        split["train"] += ordered[:4]
        split["train_core"] += ordered[:3]
        split["val"] += ordered[3:4]
        split["test"] += ordered[4:]
    return split


def check_split(split: dict[str, list[str]], files: list[str]) -> None:
    train, test = split["train"], split["test"]
    assert len(train) == 40 and len(test) == 10
    assert len(split["train_core"]) == 30 and len(split["val"]) == 10
    assert not set(train) & set(test)
    assert not set(split["train_core"]) & set(split["val"])
    assert set(split["train_core"]) | set(split["val"]) == set(train)
    assert set(train) | set(test) == set(files)
    for cls in {parse_name(r)[0] for r in files}:
        numbers = [parse_name(r)[1] for r in files if parse_name(r)[0] == cls]
        cls_test = [parse_name(r)[1] for r in test if parse_name(r)[0] == cls]
        assert cls_test == [max(numbers)], f"{cls}: test to nie model o największym numerze"
        assert sum(parse_name(r)[0] == cls for r in train) == 4


def load_split() -> dict[str, list[str]]:
    return json.loads(SPLIT_JSON.read_text(encoding="utf-8"))


def all_meshes() -> list[str]:
    split = load_split()
    return sorted(split["train"] + split["test"])


def main() -> None:
    files = sorted(p.relative_to(RAW).as_posix() for p in RAW.glob("*/*.off"))
    split = make_split(files)
    check_split(split, files)
    SPLIT_JSON.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
