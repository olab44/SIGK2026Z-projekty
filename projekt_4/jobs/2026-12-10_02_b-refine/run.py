"""Kaggle job: Model B (b_base, rafinacja siatki QEM) + diagnostyka Modelu A (a_diag).
Dane są pobierane i przygotowywane na miejscu (prepare_data.py), bo data/raw|decimated|original_norm nie są w gitcie."""
import subprocess
import sys

import torch

REPO = "https://github.com/olab44/SIGK2026Z-projekty.git"
BRANCH = "feat/p4"  # musi być wypchnięty na GitHub
CLONE = "/tmp/repo"
STEPS = 3000
RUNS = [("b_base", "b"), ("a_diag", "a")]  # (config, model)

assert torch.cuda.is_available(), "brak GPU"
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
# torch, scipy, pandas, matplotlib, pyyaml są preinstalowane
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "trimesh", "fast-simplification", "rtree",
                "huggingface_hub"], check=True)
P4 = f"{CLONE}/projekt_4"
subprocess.run([sys.executable, "prepare_data.py"], cwd=P4, check=True)
for name, model in RUNS:
    subprocess.run([sys.executable, "train.py", "--model", model, "--config", f"configs/{name}.yaml", "--seed", "0",
                    "--train_split", "train_core", "--eval_split", "val",
                    "--out", f"/kaggle/working/runs/{name}/0", "--set", f"steps={STEPS}"],
                   cwd=P4, check=True)
