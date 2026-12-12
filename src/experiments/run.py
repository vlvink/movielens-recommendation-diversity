import fcntl
import gc
import logging
import os
from pathlib import Path

import pandas as pd
import torch
from deepctr_torch.inputs import build_input_features
from recsys.config.settings import (
    EVAL_BATCH_SIZE,
    EVAL_USERS_PER_BLOCK,
    EXPECTED_DATA_HASHES,
    PROTOCOL,
    create_configurations,
)
from recsys.data.dataset import create_evaluation_context, prepare_common_data
from recsys.data.features import create_feature_columns
from recsys.experiments.artifacts import (
    hash_file,
    hash_json,
    read_json,
    write_json,
)
from recsys.experiments.context import Experiment
from recsys.experiments.environment import collect_environment
from recsys.experiments.provenance import save_sources, source_files
from recsys.experiments.registry import (
    create_run_plan,
    save_configuration_summary,
    save_epoch_table,
    update_run_registry,
)
from recsys.modeling.models import load_trained_model, parallelize
from recsys.modeling.predict import export_rankings
from recsys.modeling.train import run_training

logger = logging.getLogger(__name__)


def configure_devices(gpu_ids: list[int]) -> str:
    """Enable deterministic, full-precision CUDA execution."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available() or not gpu_ids:
        raise RuntimeError(
            "Training and full-series evaluation require a CUDA GPU."
        )
    if (
        len(set(gpu_ids)) != len(gpu_ids)
        or min(gpu_ids) < 0
        or max(gpu_ids) >= torch.cuda.device_count()
    ):
        raise ValueError("Select distinct visible CUDA device indices.")
    torch.cuda.set_device(gpu_ids[0])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return f"cuda:{gpu_ids[0]}"


def initialize_experiment(
    data_dir: Path,
    output_dir: Path,
    gpu_ids: list[int],
    batch_size: int,
    users_per_block: int,
) -> Experiment:
    """Prepare data and record the software and inputs for this series."""
    device = configure_devices(gpu_ids)
    environment = collect_environment(gpu_ids)
    files = source_files()
    code_hash = hash_json(
        {name: hash_file(path) for name, path in files.items()}
    )
    hashes = {
        name: hash_file(data_dir / name) for name in EXPECTED_DATA_HASHES
    }
    if hashes != EXPECTED_DATA_HASHES:
        raise ValueError(
            "The MovieLens files differ from the v3 input checksums."
        )
    common_dir = output_dir / "common"
    common_dir.mkdir(exist_ok=True)
    ratings, metadata, lookup, anchors, data_signature = prepare_common_data(
        data_dir, common_dir, hashes, code_hash
    )
    specification = {
        "data_signature": data_signature,
        "environment": environment,
        "eval_batch_size": batch_size,
        "eval_users_per_block": users_per_block,
    }
    signature = hash_json(specification)
    execution = output_dir / "execution.json"
    if execution.exists() and read_json(execution)["signature"] != signature:
        raise ValueError(
            "Execution environment changed. Select a new output directory."
        )
    write_json(execution, {"signature": signature, **specification})
    (output_dir / "environment.freeze.txt").write_text(
        "\n".join(environment["pip_freeze"]) + "\n", encoding="utf-8"
    )
    save_sources(files, output_dir)
    feature_index = dict(
        build_input_features(
            create_feature_columns(metadata, PROTOCOL["embedding_dims"][0])
        )
    )
    write_json(common_dir / "feature_index.json", feature_index)
    validation = create_evaluation_context(
        "validation", ratings, metadata, lookup, common_dir
    )
    return Experiment(
        output_dir,
        gpu_ids,
        device,
        ratings,
        metadata,
        lookup,
        anchors,
        signature,
        feature_index,
        validation,
        batch_size,
        users_per_block,
    )


def train_selected_runs(
    plan: pd.DataFrame,
    active_plan: pd.DataFrame,
    experiment: Experiment,
    configurations: dict[str, dict],
) -> None:
    """Train the selected runs and record completion or interruption."""
    for index, run in enumerate(
        active_plan.to_dict(orient="records"), start=1
    ):
        logger.info(f"[{index}/{len(active_plan)}] {run['run_id']}")
        status_path = experiment.output_dir / run["run_dir"] / "status.json"
        write_json(status_path, {"status": "running"})
        try:
            run_training(
                run["model_name"],
                run["config_id"],
                configurations[run["config_id"]],
                run["seed"],
                experiment,
            )
            write_json(status_path, {"status": "complete"})
        except (Exception, KeyboardInterrupt) as error:
            write_json(
                status_path,
                {
                    "status": "interrupted"
                    if isinstance(error, KeyboardInterrupt)
                    else "failed",
                    "error": f"{type(error).__name__}: {error}",
                },
            )
            raise
        finally:
            registry = update_run_registry(
                plan, experiment.output_dir, experiment.signature
            )
            save_configuration_summary(registry, experiment.output_dir)


def evaluate_saved_runs(
    active_plan: pd.DataFrame, experiment: Experiment
) -> None:
    """Evaluate selected completed checkpoints on the untouched test window."""
    planned_test_runs = active_plan.to_dict(orient="records")
    for run in planned_test_runs:
        done_path = experiment.output_dir / run["run_dir"] / "done.json"
        if not done_path.exists():
            raise FileNotFoundError(
                f"Missing training completion marker: {done_path}"
            )
    test_plan_id = hash_json([run["run_id"] for run in planned_test_runs])[:12]
    write_json(
        experiment.output_dir / f"test_plan_{test_plan_id}.json",
        {
            "experiment_signature": experiment.signature,
            "run_ids": [run["run_id"] for run in planned_test_runs],
        },
    )
    test_context = create_evaluation_context(
        "test",
        experiment.ratings,
        experiment.metadata,
        experiment.lookup,
        experiment.output_dir / "common",
    )
    test_rows = []
    for run in planned_test_runs:
        run_dir = experiment.output_dir / run["run_dir"]
        model, checkpoint = load_trained_model(
            experiment.output_dir / run["best_checkpoint"], experiment.device
        )
        if checkpoint["experiment_signature"] != experiment.signature:
            raise ValueError(
                "The checkpoint belongs to a different experiment."
            )
        network = parallelize(model, experiment.gpu_ids)
        metrics = export_rankings(
            network,
            test_context,
            run_dir,
            experiment.lookup,
            experiment.device,
            experiment.batch_size,
            experiment.users_per_block,
        )
        test_rows.append(
            {
                **{
                    key: run[key]
                    for key in [
                        "run_id",
                        "model_name",
                        "config_id",
                        "seed",
                        "embedding_dim",
                        "dnn_hidden_units",
                        "learning_rate",
                        "embedding_l2",
                    ]
                },
                **metrics,
            }
        )
        pd.DataFrame(test_rows).to_csv(
            experiment.output_dir / f"test_run_metrics_{test_plan_id}.csv",
            index=False,
        )
        del network, model, checkpoint
        gc.collect()
        torch.cuda.empty_cache()
    test_results = pd.DataFrame(test_rows)
    test_summary = test_results.groupby(["model_name", "config_id"])[
        ["ndcg_at_10", "recall_at_10", "recall_at_200"]
    ].agg(["count", "mean", "std"])
    test_summary.to_csv(
        experiment.output_dir
        / f"test_configuration_summary_{test_plan_id}.csv"
    )
    logger.info(test_summary.to_string())


def run_experiment(
    data_dir: Path,
    output_dir: Path,
    gpu_ids: list[int],
    models: list[str] | None = None,
    configs: list[str] | None = None,
    seeds: list[int] | None = None,
    train: bool = True,
    evaluate_test: bool = False,
    batch_size: int = EVAL_BATCH_SIZE,
    users_per_block: int = EVAL_USERS_PER_BLOCK,
) -> pd.DataFrame:
    """Execute the selected v3 stages and return the full run registry."""
    configurations = create_configurations()
    plan = create_run_plan(configurations)
    selected = pd.Series(True, index=plan.index)
    for column, values in (
        ("model_name", models),
        ("config_id", configs),
        ("seed", seeds),
    ):
        if values is not None:
            if not values or not set(values).issubset(plan[column]):
                raise ValueError(f"Invalid selection for {column}: {values}")
            selected &= plan[column].isin(values)
    active = plan[selected]
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another process is using {output_dir}."
            ) from error
        experiment = initialize_experiment(
            data_dir.expanduser().resolve(),
            output_dir,
            gpu_ids,
            batch_size,
            users_per_block,
        )
        plan.to_csv(output_dir / "run_plan.csv", index=False)
        write_json(output_dir / "configurations.json", configurations)
        logger.info("Selected %d of %d runs.", len(active), len(plan))
        registry = update_run_registry(plan, output_dir, experiment.signature)
        if train:
            train_selected_runs(plan, active, experiment, configurations)
            registry = update_run_registry(
                plan, output_dir, experiment.signature
            )
        save_configuration_summary(registry, output_dir)
        save_epoch_table(plan, output_dir)
        if evaluate_test:
            evaluate_saved_runs(active, experiment)
    return registry
