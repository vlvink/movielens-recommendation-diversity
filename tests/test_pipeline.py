import fcntl
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from recsys.config.settings import (
    EXPECTED_DATA_HASHES,
    PROTOCOL,
    create_configurations,
    default_data_dir,
)
from recsys.data.dataset import (
    create_feature_metadata,
    create_lookup_tables,
    generate_training_anchors,
    load_tables,
)
from recsys.experiments import run as experiment
from recsys.experiments.artifacts import hash_file, read_json
from recsys.experiments.registry import create_run_plan
from recsys.experiments.run import run_experiment
from recsys.experiments.staging import stage_snapshot
from recsys.modeling import train as training
from recsys.modeling.models import load_trained_model
from recsys.modeling.predict import rank_user


@pytest.fixture
def movielens(tmp_path: Path) -> Path:
    """Create a small warm catalog with tied timestamps and both holdouts."""
    data = tmp_path / "ml-1m"
    data.mkdir()
    (data / "users.dat").write_text("1::F::25::1::00000\n2::M::35::2::00001\n")
    (data / "movies.dat").write_text(
        "".join(
            f"{i}::Film {i} ({1990 + i % 3})::Drama|Action\n"
            for i in range(1, 221)
        )
    )
    lines = [f"2::{i}::2::1\n" for i in range(1, 221)]
    lines.extend(f"1::{i}::5::{max(2, i)}\n" for i in range(1, 7))
    lines += ["1::7::5::975768739\n", "1::8::4::978133368\n"]
    (data / "ratings.dat").write_text("".join(lines))
    return data


@pytest.fixture
def cpu_series(movielens: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the numerical pipeline on CPU with the fixture's input hashes."""

    def cpu_device(gpu_ids: list[int]) -> str:
        """Select CPU for this fixture."""
        return "cpu"

    monkeypatch.setattr(experiment, "configure_devices", cpu_device)
    monkeypatch.setattr(
        experiment,
        "EXPECTED_DATA_HASHES",
        {p.name: hash_file(p) for p in movielens.iterdir()},
    )
    monkeypatch.setitem(PROTOCOL, "max_epochs", 2)
    torch.set_num_threads(1)


def test_bundled_movielens() -> None:
    """Verify that the default inputs match the recorded MovieLens release."""
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw" / "ml-1m"
    assert default_data_dir(root) == raw
    assert (raw / "README").is_file()
    assert {
        name: hash_file(raw / name) for name in EXPECTED_DATA_HASHES
    } == EXPECTED_DATA_HASHES


def test_plan() -> None:
    """Cover the complete grid with three repeats for every configuration."""
    plan = create_run_plan(create_configurations())
    assert len(plan) == plan.run_id.nunique() == 216
    assert (plan.groupby(["model_name", "config_id"]).size() == 3).all()
    assert plan.best_checkpoint.nunique() == 216


def test_sampling(movielens: Path) -> None:
    """Exclude contemporaneous events from history and observed negatives."""
    ratings, users, movies = load_tables(movielens)
    metadata = create_feature_metadata(ratings, users, movies)
    lookup = create_lookup_tables(users, movies, metadata)
    anchors = generate_training_anchors(ratings, lookup)
    assert anchors["lengths"].tolist() == [0, 0, 2, 3, 4, 5]
    assert anchors["history"][2, :2].tolist() == [1, 2]
    for index, row in enumerate(anchors["items"]):
        assert len(set(row[1:])) == 4
        assert min(row[1:]) > max(2, index + 1)


def test_ranking_ties() -> None:
    """Exclude seen items and resolve score ties by original movie ID."""
    catalog = np.arange(205, 0, -1)
    movies, scores, metrics = rank_user(
        1,
        catalog,
        np.ones(205),
        np.array([1, 2]),
        [3, 203],
        1.0 / np.log2(np.arange(2, 12)),
        200,
    )
    np.testing.assert_array_equal(movies, np.arange(3, 203))
    assert len(scores) == 200
    assert metrics["recall_at_10"] == metrics["recall_at_200"] == 0.5


@pytest.mark.parametrize("model_name", ["deepfm", "dcn_m", "din"])
def test_train_stage_evaluate(
    model_name: str,
    movielens: Path,
    cpu_series: None,
    tmp_path: Path,
) -> None:
    """Train a library model, restore it, stage it and evaluate a holdout."""
    config = next(iter(create_configurations()))
    output = tmp_path / "models"
    registry = run_experiment(
        movielens, output, [], [model_name], [config], [101]
    )
    row = registry[registry.status == "complete"].iloc[0]
    assert row.run_id == f"{model_name}_{config}_seed101"
    model, checkpoint = load_trained_model(output / row.best_checkpoint)
    assert not model.training
    assert checkpoint["epoch"] in (1, 2)
    assert not list(output.glob("test_plan*"))
    snapshot = tmp_path / "test-snapshot"
    stage_snapshot(output, snapshot)
    assert os.path.samefile(
        output / row.best_checkpoint, snapshot / row.best_checkpoint
    )
    assert not os.path.samefile(
        output / "run_plan.csv", snapshot / "run_plan.csv"
    )
    assert not (snapshot / ".training.lock").exists()
    run_experiment(
        movielens,
        snapshot,
        [],
        [model_name],
        [config],
        [101],
        train=False,
        evaluate_test=True,
    )
    with np.load(snapshot / row.run_dir / "test_candidates.npz") as pool:
        assert pool["movie_ids"].shape == (1, 200)
        assert np.all(np.diff(pool["scores"][0]) <= 0)
        assert set(pool["movie_ids"][0]).isdisjoint(range(1, 8))
    assert not (output / row.run_dir / "test_candidates.npz").exists()
    assert len(list(snapshot.glob("test_configuration_summary_*.csv"))) == 1
    assert len(pd.read_csv(output / "epoch_metrics.csv")) == 2
    assert (output / "src" / "config" / "protocol.json").is_file()
    with pytest.raises(FileExistsError):
        stage_snapshot(output, snapshot)


def test_resume(
    movielens: Path,
    cpu_series: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match an uninterrupted run after resuming from the first epoch."""
    config = next(iter(create_configurations()))
    selection = ([], ["deepfm"], [config], [101])
    reference = tmp_path / "uninterrupted"
    complete = run_experiment(movielens, reference, *selection)
    row = complete.loc[complete.status == "complete"].iloc[0]
    output = tmp_path / "resumed"
    with monkeypatch.context() as patch:
        original = training.complete_epoch

        def interrupt_after_epoch(
            model: torch.nn.Module,
            network: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            state: dict,
            series: experiment.Experiment,
            run_dir: Path,
            last_path: Path,
        ) -> None:
            """Interrupt after an epoch has reached durable storage."""
            original(
                model, network, optimizer, state, series, run_dir, last_path
            )
            raise KeyboardInterrupt

        patch.setattr(training, "complete_epoch", interrupt_after_epoch)
        with pytest.raises(KeyboardInterrupt):
            run_experiment(movielens, output, *selection)
    assert (
        read_json(output / row.run_dir / "status.json")["status"]
        == "interrupted"
    )
    run_experiment(movielens, output, *selection)
    expected, _ = load_trained_model(reference / row.best_checkpoint)
    actual, _ = load_trained_model(output / row.best_checkpoint)
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(
            value, actual.state_dict()[name], rtol=0, atol=0
        )
    for target in [reference, output]:
        assert len(pd.read_csv(target / "epoch_metrics.csv")) == 2
    pd.testing.assert_frame_equal(
        pd.read_csv(reference / row.epochs_csv).drop(columns="seconds"),
        pd.read_csv(output / row.epochs_csv).drop(columns="seconds"),
        check_exact=True,
    )
    before = hash_file(output / row.last_checkpoint)
    run_experiment(movielens, output, *selection)
    assert hash_file(output / row.last_checkpoint) == before


def test_stage_rejects_symlink(tmp_path: Path) -> None:
    """Reject linked input and leave a retryable snapshot destination."""
    source = tmp_path / "series"
    source.mkdir()
    (source / "link").symlink_to(tmp_path)
    destination = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="symbolic link"):
        stage_snapshot(source, destination)
    assert not destination.exists()
    with pytest.raises(ValueError):
        stage_snapshot(source, source / "inside")


def test_input_mismatch(
    movielens: Path,
    cpu_series: None,
    tmp_path: Path,
) -> None:
    """Reject modified inputs before writing any training artifacts."""
    with (movielens / "movies.dat").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksums"):
        run_experiment(movielens, tmp_path / "out", [])
    assert not (tmp_path / "out" / "common").exists()


def test_stage_busy_snapshot(tmp_path: Path) -> None:
    """Refuse a snapshot while the original training lock is held."""
    source = tmp_path / "source"
    source.mkdir()
    with (source / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="in use"):
            stage_snapshot(source, tmp_path / "busy")
    assert not (tmp_path / "busy").exists()
