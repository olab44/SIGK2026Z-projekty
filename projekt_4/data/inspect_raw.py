"""Krok 2: inspekcja pobranych plików -> data/raw_inventory.txt."""
from collections import Counter

from common.paths import DATA, RAW


def main() -> None:
    files = sorted(p for p in RAW.rglob("*")
                   if p.is_file() and not any(part.startswith(".") for part in p.relative_to(RAW).parts))
    meshes = [p for p in files if p.parent != RAW]
    per_class = Counter(p.parent.name for p in meshes)

    lines = [f"Pliki ogółem: {len(files)} (w tym siatki: {len(meshes)})",
             f"Rozszerzenia siatek: {dict(Counter(p.suffix for p in meshes))}",
             f"Pozostałe pliki: {[p.name for p in files if p.parent == RAW]}",
             f"Liczba klas: {len(per_class)}", ""]
    for cls in sorted(per_class):
        names = ", ".join(p.name for p in meshes if p.parent.name == cls)
        lines.append(f"{cls} ({per_class[cls]}): {names}")

    text = "\n".join(lines) + "\n"
    (DATA / "raw_inventory.txt").write_text(text, encoding="utf-8")
    print(text)

    assert len(meshes) == 50 and len(per_class) == 10 and set(per_class.values()) == {5}, \
        "Oczekiwano 10 klas po 5 siatek -- ustalić z prowadzącym przed dalszymi krokami."


if __name__ == "__main__":
    main()
