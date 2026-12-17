"""Krok 9: testy MeshDataset."""
import torch
from torch.utils.data import DataLoader

from common.seed import set_seed
from data.dataset import MeshDataset


def main() -> None:
    set_seed()
    for split, size in (("train", 40), ("train_core", 30), ("val", 10), ("test", 10)):
        dataset = MeshDataset(split, fixed=False)  # val/test domyślnie mają stałe próbkowanie
        assert len(dataset) == size
        for i in range(len(dataset)):
            a, b = dataset[i]["points"], dataset[i]["points"]
            assert a.shape == (2048, 6) and a.dtype == torch.float32
            assert not torch.equal(a, b), "próbkowanie nie jest losowe"
            assert a[:, :3].abs().max() <= 1.0 + 1e-5, dataset.names[i]
            assert torch.isfinite(a).all()

    val = MeshDataset("val")
    assert torch.equal(val[0]["points"], val[0]["points"]), "val powinno być deterministyczne"
    assert torch.equal(val[0]["gt_points"], val[0]["gt_points"])

    noise = 0.005
    augmented = MeshDataset("train", augment=True, noise_std=noise)
    for sample in (augmented[i] for i in range(len(augmented))):
        assert sample["points"][:, :3].abs().max() <= augmented.scale_range[1] + 3 * noise + 1e-5
        lengths = sample["points"][:, 3:].norm(dim=1)
        assert torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5)

    for workers in (0, 2):
        loader = DataLoader(MeshDataset("train", augment=True), batch_size=8, shuffle=True,
                            num_workers=workers)
        batches = list(loader)
        assert sum(len(b["name"]) for b in batches) == 40
        assert batches[0]["points"].shape == (8, 2048, 6)

    set_seed()
    first = MeshDataset("train")[0]["points"]
    set_seed()
    assert torch.equal(first, MeshDataset("train")[0]["points"]), "set_seed nie daje powtarzalności"
    print("MeshDataset: wszystkie testy OK")


if __name__ == "__main__":
    main()
