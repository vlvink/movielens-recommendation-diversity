import itertools
from pathlib import Path

import pandas as pd
from recsys.config.settings import PROTOCOL
from recsys.experiments.artifacts import checkpoint_filename, read_json


def create_run_plan(configurations: dict[str, dict]) -> pd.DataFrame:
    """List every planned model, configuration, seed and artifact path."""
    rows = []
    for model_name, config_id, seed in itertools.product(
        PROTOCOL["models"], configurations, PROTOCOL["training_seeds"]
    ):
        parameters = configurations[config_id]
        relative_dir = Path(model_name) / config_id / f"seed_{seed}"
        rows.append(
            {
                "run_id": f"{model_name}_{config_id}_seed{seed}",
                "model_name": model_name,
                "config_id": config_id,
                "seed": seed,
                "embedding_dim": parameters["embedding_dim"],
                "dnn_hidden_units": "x".join(
                    map(str, parameters["dnn_hidden_units"])
                ),
                "learning_rate": parameters["learning_rate"],
                "embedding_l2": parameters["embedding_l2"],
                "run_dir": str(relative_dir),
                "best_checkpoint": str(
                    relative_dir
                    / checkpoint_filename(model_name, config_id, seed, "best")
                ),
                "last_checkpoint": str(
                    relative_dir
                    / checkpoint_filename(model_name, config_id, seed, "last")
                ),
                "validation_candidates": str(
                    relative_dir / "validation_candidates.npz"
                ),
                "validation_per_user": str(
                    relative_dir / "validation_per_user.csv"
                ),
                "epochs_csv": str(relative_dir / "epochs.csv"),
            }
        )
    return pd.DataFrame(rows)


def update_run_registry(
    plan: pd.DataFrame, output_dir: Path, signature: str
) -> pd.DataFrame:
    """Refresh the experiment registry from saved run states and metrics."""
    rows = []
    for row in plan.to_dict(orient="records"):
        run_dir = output_dir / row["run_dir"]
        entry = {**row, "status": "pending"}
        status_path = run_dir / "status.json"
        if status_path.exists():
            entry.update(read_json(status_path))
        done_path = run_dir / "done.json"
        if done_path.exists():
            done = read_json(done_path)
            if done["experiment_signature"] != signature:
                raise ValueError(f"Incompatible run in registry: {run_dir}")
            entry.update(
                {
                    key: value
                    for key, value in done.items()
                    if key not in {"hyperparameters", "peak_memory_bytes"}
                }
            )
            entry["peak_gpu_memory_bytes"] = max(
                done["peak_memory_bytes"], default=0
            )
            required_keys = [
                "best_checkpoint",
                "last_checkpoint",
                "validation_candidates",
                "validation_per_user",
                "epochs_csv",
            ]
            missing = [
                row[key]
                for key in required_keys
                if not (output_dir / row[key]).exists()
            ]
            entry["status"] = "missing_artifacts" if missing else "complete"
            if missing:
                entry["error"] = "Missing artifacts: " + ", ".join(missing)
            else:
                entry.pop("error", None)
        elif (
            not status_path.exists()
            and (output_dir / row["last_checkpoint"]).exists()
        ):
            entry["status"] = "resumable"
        rows.append(entry)
    registry = pd.DataFrame(rows)
    temporary = output_dir / "run_registry.csv.tmp"
    registry.to_csv(temporary, index=False)
    temporary.replace(output_dir / "run_registry.csv")
    return registry


def save_configuration_summary(
    registry: pd.DataFrame, output_dir: Path
) -> pd.DataFrame:
    """Summarize completed seed repeats separately for each configuration."""
    completed = registry[registry.status == "complete"]
    if completed.empty:
        return pd.DataFrame()
    keys = [
        "model_name",
        "config_id",
        "embedding_dim",
        "dnn_hidden_units",
        "learning_rate",
        "embedding_l2",
    ]
    summary = completed.groupby(keys, as_index=False).agg(
        completed_seeds=("seed", "nunique"),
        validation_ndcg_mean=("validation_ndcg_at_10", "mean"),
        validation_ndcg_std=("validation_ndcg_at_10", "std"),
        validation_recall_10_mean=("validation_recall_at_10", "mean"),
        validation_recall_10_std=("validation_recall_at_10", "std"),
        validation_recall_200_mean=("validation_recall_at_200", "mean"),
        validation_recall_200_std=("validation_recall_at_200", "std"),
        best_epoch_mean=("best_epoch", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
        parameter_count=("parameter_count", "first"),
        peak_gpu_memory_bytes=("peak_gpu_memory_bytes", "max"),
    )
    summary["complete_seed_set"] = summary.completed_seeds == len(
        PROTOCOL["training_seeds"]
    )
    summary.to_csv(output_dir / "configuration_summary.csv", index=False)
    return summary


def save_epoch_table(plan: pd.DataFrame, output_dir: Path) -> None:
    """Combine epoch metrics with their run identifiers."""
    tables = []
    for row in plan.to_dict(orient="records"):
        path = output_dir / row["epochs_csv"]
        if path.exists():
            table = pd.read_csv(path)
            for key in ["run_id", "model_name", "config_id", "seed"]:
                table[key] = row[key]
            tables.append(table)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(
            output_dir / "epoch_metrics.csv", index=False
        )
