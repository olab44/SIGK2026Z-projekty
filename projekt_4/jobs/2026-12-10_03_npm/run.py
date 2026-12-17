"""Kaggle job: NPM (npm_base, npm_aux): trening na train_core -> val, potem ewaluacja na val (tabela + siatki)."""
import shutil
import subprocess
import sys

import torch

REPO = "https://github.com/olab44/SIGK2026Z-projekty.git"
BRANCH = "feat/p4"  # musi być wypchnięty na GitHub
CLONE = "/tmp/repo"
STEPS = 10000
RUNS = ["npm_base", "npm_aux"]

assert torch.cuda.is_available(), "brak GPU"
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CLONE], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "trimesh", "fast-simplification", "rtree",
                "huggingface_hub"], check=True)
P4 = f"{CLONE}/projekt_4"
subprocess.run([sys.executable, "prepare_data.py"], cwd=P4, check=True)
for name in RUNS:
    subprocess.run([sys.executable, "-m", "npm.train", "--config", f"configs/{name}.yaml", "--seed", "0",
                    "--train_split", "train_core", "--eval_split", "val",
                    "--out", f"/kaggle/working/runs/{name}/0", "--set", f"steps={STEPS}"], cwd=P4, check=True)
subprocess.run([sys.executable, "-m", "npm.eval", "--split", "val", "--out", "/kaggle/working/results",
                "--runs", *[f"{n}=/kaggle/working/runs/{n}" for n in RUNS]], cwd=P4, check=True)
shutil.copytree(f"{P4}/data/npm/coarse", "/kaggle/working/coarse", dirs_exist_ok=True)
