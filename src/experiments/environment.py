import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys

import numpy as np
import torch
from recsys.config.settings import PROTOCOL


def collect_environment(gpu_ids: list[int]) -> dict:
    """Record the software and devices used for training."""
    distribution = importlib.metadata.distribution("deepctr-torch")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if commit != PROTOCOL["deepctr_commit"]:
        raise RuntimeError(
            "Install the pinned DeepCTR-Torch commit with uv sync --locked."
        )
    freeze = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "pip",
            "freeze",
            "--exclude",
            "movielens-recsys",
        ],
        text=True,
    ).splitlines()
    freeze.append(
        "movielens-recsys==" + importlib.metadata.version("movielens-recsys")
    )
    driver = None
    if shutil.which("nvidia-smi"):
        driver = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            .strip()
            .splitlines()
        )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "driver": driver,
        "gpu_ids": gpu_ids,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": [
            {
                "name": torch.cuda.get_device_name(index),
                "memory": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in gpu_ids
        ],
        "pip_freeze": sorted(freeze),
        "deepctr_source": direct_url,
    }


def seed_training(seed: int) -> None:
    """Seed the random generators used during model training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict:
    """Capture random-generator states for epoch-boundary continuation."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state: dict) -> None:
    """Restore the random-generator states of a saved training run."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
