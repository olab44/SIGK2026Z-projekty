"""Metryki raportu dla wczytanych siatek po normalizacji do [-1, 1]³."""

from dataclasses import dataclass

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

SEEDS = (1234, 2234, 3234)
N = 10_000
SIZE = 384


def _masks(mesh):
    """13 rzutów ortograficznych, ta sama skala w każdej rekonstrukcji."""
    masks = []
    for angle, count in ((0, 4), (30, 8), (90, 1)):
        pitch = np.deg2rad(angle)
        for i in range(count):
            yaw = np.deg2rad(45 * i)
            right = [-np.sin(yaw), np.cos(yaw), 0]
            ray = [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
            frame = np.column_stack((right, np.cross(ray, right)))
            xy = np.rint((mesh.vertices @ frame / np.sqrt(3) + 1) * (SIZE - 1) / 2).astype(int)
            mask = Image.new("1", (SIZE, SIZE))
            draw = ImageDraw.Draw(mask)
            for triangle in xy[mesh.faces].reshape(-1, 6).tolist():
                draw.polygon(triangle, fill=1)
            masks.append(np.asarray(mask))
    return np.stack(masks)


@dataclass
class _Reference:
    masks: np.ndarray
    samples: list


def prepare_reference(original):
    """Opcjonalnie wywołaj raz przed porównaniem kilku wersji tego samego obiektu."""
    samples = []
    for seed in SEEDS:
        points, faces = trimesh.sample.sample_surface(original, N, seed=np.random.default_rng(seed))
        samples.append((points, original.face_normals[faces], cKDTree(points)))
    return _Reference(_masks(original), samples)


def evaluate(original, decoded) -> dict[str, float]:
    """Przyjmuje dwie siatki Trimesh lub wynik prepare_reference i siatkę Trimesh."""
    ref = original if isinstance(original, _Reference) else prepare_reference(original)
    scores = []
    for seed, (points, normals, tree) in zip(SEEDS, ref.samples):
        other, _ = trimesh.sample.sample_surface(decoded, N, seed=np.random.default_rng(seed + 1))
        a = cKDTree(other).query(points)[0]
        b = tree.query(other)[0]
        # W07, slajd 26: sumy kwadratów. D1: suma średnich bez kwadratu.
        chamfer = N * (np.mean(a**2) + np.mean(b**2))
        d1 = a.mean() + b.mean()

        # RMSE według treści zadania, z zachowaniem znaku iloczynu skalarnego.
        _, _, faces = trimesh.proximity.closest_point(decoded, points)
        matched = decoded.face_normals[faces]
        valid = (np.linalg.norm(normals, axis=1) > 1e-6) & (np.linalg.norm(matched, axis=1) > 1e-6)
        if not valid.any():
            raise ValueError("Brak par poprawnych normalnych do obliczenia RMSE.")
        dots = (normals[valid] * matched[valid]).sum(axis=1).clip(-1, 1)
        angles = np.degrees(np.arccos(dots))
        scores.append((chamfer, d1, np.sqrt(np.mean(angles**2))))

    reconstructed = _masks(decoded)
    intersection = (ref.masks & reconstructed).sum(axis=(1, 2))
    union = (ref.masks | reconstructed).sum(axis=(1, 2))
    chamfer, d1, rmse = np.mean(scores, axis=0)
    return {
        "chamfer": float(chamfer),
        "d1": float(d1),
        "rmse_deg": float(rmse),
        "iou_pct": float(100 * np.mean(intersection / union)),
    }
