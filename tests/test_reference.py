import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch
from recsys.config.settings import (
    EXPECTED_DATA_HASHES,
    PROTOCOL,
    create_configurations,
)
from recsys.data.dataset import create_evaluation_context, prepare_common_data
from recsys.experiments.artifacts import hash_file, read_json
from recsys.experiments.context import Experiment
from recsys.experiments.registry import create_run_plan
from recsys.modeling.models import load_trained_model
from recsys.modeling.predict import rank_evaluation_users
from recsys.modeling.train import train_one_epoch


def load_reference(path: Path) -> ModuleType:
    """Load the historical trainer after verifying its server digest."""
    digest = "3f9fb8b159c34d5d3d5d35543ca17aadbbb219d7c144bcfa986186242d3db795"
    assert hash_file(path) == digest
    spec = importlib.util.spec_from_file_location("server_trainer", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_epoch(
    old: ModuleType,
    weights: Path,
    series: Experiment,
) -> None:
    """Compare one CPU epoch, including the optimizer update and buffers."""
    original, _ = old.load_trained_model(weights)
    current, _ = load_trained_model(weights)
    optimizers = [
        torch.optim.Adam(m.parameters(), lr=0.001) for m in (original, current)
    ]
    old.ANCHORS = series.anchors
    old.seed_training(101)
    expected = old.train_one_epoch(original, original, optimizers[0], 101, 0)
    old.seed_training(101)
    actual = train_one_epoch(current, current, optimizers[1], 101, 0, series)
    assert actual == expected
    for name, value in original.state_dict().items():
        torch.testing.assert_close(
            value, current.state_dict()[name], rtol=0, atol=0
        )


def test_server_parity(tmp_path: Path) -> None:
    """Compare real MovieLens artifacts, training and ranking with v3."""
    reference_root = os.getenv("RECSYS_REFERENCE_ROOT")
    if not reference_root:
        pytest.skip("Set RECSYS_REFERENCE_ROOT to a local server snapshot.")
    root = Path(reference_root)
    data = root / "ml-1m"
    snapshot = root / "results" / PROTOCOL["version"]
    old = load_reference(root / "train_base_models.py")
    old.CONFIGURATIONS = old.create_configurations()
    assert old.PROTOCOL == PROTOCOL
    pd.testing.assert_frame_equal(
        old.create_run_plan(),
        create_run_plan(create_configurations()),
        check_exact=True,
    )
    hashes = {name: hash_file(data / name) for name in EXPECTED_DATA_HASHES}
    assert hashes == EXPECTED_DATA_HASHES
    ratings, metadata, lookup, anchors, _ = prepare_common_data(
        data,
        tmp_path,
        hashes,
        "reference-comparison",
    )
    historical = read_json(snapshot / "common" / "manifest.json")
    assert (
        read_json(tmp_path / "manifest.json")["files"] == historical["files"]
    )
    old.RATINGS, old.FEATURE_METADATA, old.LOOKUP = ratings, metadata, lookup
    old.DEVICE = "cpu"
    old.COMMON_DIR = tmp_path / "reference"
    old.COMMON_DIR.mkdir()
    torch.set_num_threads(2)
    config = "emb32_mlp128x64_lr1e-03_reg0e+00"
    sample = {name: values[:32] for name, values in anchors.items()}
    for period in ("validation", "test"):
        original_context = old.create_evaluation_context(period)
        context = create_evaluation_context(
            period, ratings, metadata, lookup, tmp_path
        )
        cohort = f"{period}_cohort.json"
        assert hash_file(tmp_path / cohort) == hash_file(
            old.COMMON_DIR / cohort
        )
        for key in ("users", "history", "lengths"):
            np.testing.assert_array_equal(context[key], original_context[key])
            context[key] = context[key][:8]
            original_context[key] = original_context[key][:8]
        for name in PROTOCOL["models"]:
            weights = (
                snapshot
                / name
                / config
                / "seed_101"
                / f"{name}_{config}_seed101_best.pt"
            )
            original, _ = old.load_trained_model(weights)
            current, _ = load_trained_model(weights)
            expected, pool = old.rank_evaluation_users(
                original, original_context
            )
            actual, candidates = rank_evaluation_users(
                current, context, lookup, "cpu"
            )
            pd.testing.assert_frame_equal(expected, actual, check_exact=True)
            for key, values in pool.items():
                np.testing.assert_array_equal(values, candidates[key])
            if period == "validation":
                series = Experiment(
                    tmp_path,
                    [],
                    "cpu",
                    ratings,
                    metadata,
                    lookup,
                    sample,
                    "reference",
                    {},
                    context,
                    8192,
                    8,
                )
                compare_epoch(old, weights, series)
