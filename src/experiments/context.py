from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Experiment:
    """Hold the data, settings and identity of one training series."""

    output_dir: Path
    gpu_ids: list[int]
    device: str
    ratings: pd.DataFrame
    metadata: dict
    lookup: dict[str, np.ndarray]
    anchors: dict[str, np.ndarray]
    signature: str
    feature_index: dict
    validation: dict
    batch_size: int
    users_per_block: int
