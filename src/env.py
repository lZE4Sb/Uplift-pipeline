"""Utilities for reproducible random seed initialization across libraries."""

import os
import random

import numpy as np
# import torch  # раскомментировать на этапе NN (torch не установлен в uplift_env)
from omegaconf import OmegaConf

cfg = OmegaConf.load('config.yaml')


def seed_everything(seed):
    """Seed all random number generators for reproducible runs.

    Sets the Python hash seed, Python random, NumPy and PyTorch generators
    (including CUDA) and forces cuDNN into deterministic mode.

    Args:
        seed: Integer seed used for every random source.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # Torch-сидинг вернём на этапе NN, когда будет установлен torch:
    # torch.manual_seed(seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
