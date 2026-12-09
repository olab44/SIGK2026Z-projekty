"""Jedno miejsce na ziarna losowości."""
import random

import numpy as np
import torch

TRAIN_SEED = 42
EVAL_SEED = 1234


def set_seed(seed: int = TRAIN_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
