"""Krok 2: pobranie zbioru do data/raw/."""
from huggingface_hub import snapshot_download

from common.paths import RAW

REPO_ID = "MichielBontenbal/ModelNet10_small"
# Wersja zbioru przypięta, żeby wyniki były odtwarzalne.
REVISION = "c1f927ead4e4ce109c4af3deb685f4fdf585fdb0"


def main() -> None:
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
                      local_dir=RAW, allow_patterns=["*.off", "README.md"])


if __name__ == "__main__":
    main()
