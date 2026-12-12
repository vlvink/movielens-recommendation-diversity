import gc
import hashlib
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from recsys.config.settings import PROTOCOL
from recsys.data.features import training_batch
from recsys.experiments.artifacts import (
    checkpoint_filename,
    hash_json,
    read_json,
    save_checkpoint,
    write_json,
)
from recsys.experiments.context import Experiment
from recsys.experiments.environment import (
    capture_rng,
    restore_rng,
    seed_training,
)
from recsys.modeling.models import create_model, parallelize
from recsys.modeling.predict import (
    export_rankings,
    rank_evaluation_users,
    summarize_metrics,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: torch.nn.Module,
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    seed: int,
    epoch_index: int,
    experiment: Experiment,
) -> dict:
    """Train one complete epoch with the shared global example permutation."""
    network.train()
    row_count = len(experiment.anchors["users"]) * (
        1 + PROTOCOL["negative_count"]
    )
    generator = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, epoch_index, 12345]))
    )
    order = generator.permutation(row_count)
    order_hash = hashlib.sha256(
        order.astype("<i8", copy=False).tobytes()
    ).hexdigest()
    accumulated_bce = torch.zeros((), device=experiment.device)
    accumulated_loss = torch.zeros((), device=experiment.device)
    batch_size = PROTOCOL["global_batch_size"]
    progress = tqdm(
        range(0, row_count, batch_size),
        desc=f"Epoch {epoch_index + 1}",
        leave=False,
        disable=None,
    )
    for start in progress:
        features, labels = training_batch(
            order[start : start + batch_size],
            experiment.anchors,
            experiment.lookup,
            experiment.device,
        )
        optimizer.zero_grad(set_to_none=True)
        probabilities = network(features).reshape(-1)
        bce = F.binary_cross_entropy(probabilities, labels, reduction="mean")
        loss = bce + model.get_regularization_loss().sum()
        loss.backward()
        optimizer.step()
        accumulated_bce += bce.detach() * len(labels)
        accumulated_loss += loss.detach() * len(labels)
    result = {
        "train_bce": float(accumulated_bce.item() / row_count),
        "train_loss": float(accumulated_loss.item() / row_count),
        "permutation_sha256": order_hash,
    }
    if not math.isfinite(result["train_loss"]):
        raise FloatingPointError("Non-finite training loss.")
    return result


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy model parameters and buffers to portable CPU tensors."""
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def write_best_weights(
    run_dir: Path, state: dict, experiment: Experiment
) -> None:
    """Export the best model separately from its resumable training state."""
    run = state["run"]
    filename = checkpoint_filename(
        run["model_name"], run["config_id"], run["seed"], "best"
    )
    save_checkpoint(
        run_dir / filename,
        {
            "model_state_dict": state["best_model_state"],
            "model_name": state["run"]["model_name"],
            "config_id": state["run"]["config_id"],
            "run_id": state["run"]["run_id"],
            "hyperparameters": state["run"]["hyperparameters"],
            "seed": state["run"]["seed"],
            "epoch": state["best_epoch"],
            "validation_ndcg_at_10": state["best_score"],
            "feature_metadata": experiment.metadata,
            "feature_index": dict(experiment.feature_index),
            "protocol": PROTOCOL,
            "experiment_signature": experiment.signature,
        },
    )


def read_completed_run(
    run_dir: Path, best_path: Path, last_path: Path, run_signature: str
) -> dict:
    """Validate the saved completion marker and required artifacts."""
    done = read_json(run_dir / "done.json")
    if done["run_signature"] != run_signature:
        raise ValueError(f"Incompatible completed run: {run_dir}")
    required_files = [
        best_path,
        last_path,
        run_dir / "validation_candidates.npz",
        run_dir / "validation_per_user.csv",
        run_dir / "epochs.csv",
    ]
    for artifact in required_files:
        if not artifact.exists():
            raise FileNotFoundError(
                f"Missing artifact of a completed run: {artifact}"
            )
    logger.info("Already complete: %s", run_dir)
    return done


def update_best_epoch(
    state: dict, model: torch.nn.Module, score: float, epoch: int
) -> bool:
    """Track the best weights and update the separate patience threshold."""
    if not math.isfinite(score):
        raise FloatingPointError("Non-finite validation NDCG.")
    improved = score > state["best_score"]
    if improved:
        state["best_score"] = score
        state["best_epoch"] = epoch
        state["best_model_state"] = cpu_state_dict(model)
    if score > state["patience_score"] + PROTOCOL["min_delta"]:
        state["patience_score"] = score
        state["bad_epochs"] = 0
    else:
        state["bad_epochs"] += 1
    return improved


def complete_epoch(
    model: torch.nn.Module,
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: dict,
    experiment: Experiment,
    run_dir: Path,
    last_path: Path,
) -> None:
    """Train, validate and persist one resumable epoch."""
    epoch_index = state["next_epoch"]
    for gpu_id in experiment.gpu_ids:
        torch.cuda.synchronize(gpu_id)
        torch.cuda.reset_peak_memory_stats(gpu_id)
    started = time.perf_counter()
    training = train_one_epoch(
        model,
        network,
        optimizer,
        state["run"]["seed"],
        epoch_index,
        experiment,
    )
    metrics, _ = rank_evaluation_users(
        network,
        experiment.validation,
        experiment.lookup,
        experiment.device,
        experiment.batch_size,
        experiment.users_per_block,
    )
    validation = summarize_metrics(metrics)
    score = validation["ndcg_at_10"]
    improved = update_best_epoch(state, model, score, epoch_index + 1)
    for gpu_id in experiment.gpu_ids:
        torch.cuda.synchronize(gpu_id)
    seconds = time.perf_counter() - started
    state["elapsed_seconds"] += seconds
    state["peak_memory_bytes"] = [
        max(previous, torch.cuda.max_memory_allocated(gpu_id))
        for previous, gpu_id in zip(
            state["peak_memory_bytes"], experiment.gpu_ids
        )
    ]
    state["history"].append(
        {
            "epoch": epoch_index + 1,
            **training,
            **{
                f"validation_{name}": value
                for name, value in validation.items()
            },
            "seconds": seconds,
        }
    )
    state.update(
        {
            "next_epoch": epoch_index + 1,
            "model_state": cpu_state_dict(model),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng(),
        }
    )
    save_checkpoint(last_path, state)
    if improved:
        write_best_weights(run_dir, state, experiment)
    pd.DataFrame(state["history"]).to_csv(run_dir / "epochs.csv", index=False)
    logger.info(
        f"{state['run']['run_id']} "
        f"epoch={epoch_index + 1} NDCG@10={score:.6f} "
        f"best={state['best_score']:.6f} time={seconds:.1f}s"
    )


def load_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    experiment: Experiment,
    run_specification: dict,
    run_signature: str,
    run_dir: Path,
    last_path: Path,
) -> dict:
    """Restore the epoch boundary or initialize bookkeeping for a new run."""
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["run_signature"] != run_signature:
            raise ValueError(f"Incompatible checkpoint: {last_path}")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng(state["rng_state"])
        write_best_weights(run_dir, state, experiment)
        logger.info(
            f"Resume {run_specification['run_id']} at epoch "
            f"{state['next_epoch'] + 1}"
        )
    else:
        state = {
            "run": run_specification,
            "run_signature": run_signature,
            "next_epoch": 0,
            "best_score": -1.0,
            "best_epoch": 0,
            "patience_score": -1.0,
            "bad_epochs": 0,
            "history": [],
            "elapsed_seconds": 0.0,
            "peak_memory_bytes": [0] * len(experiment.gpu_ids),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
        }
        write_json(run_dir / "run.json", run_specification)
    return state


def export_completed_run(
    model: torch.nn.Module,
    network: torch.nn.Module,
    experiment: Experiment,
    state: dict,
    run_dir: Path,
    best_path: Path,
    last_path: Path,
) -> dict:
    """Write best weights, validation candidates and the completion marker."""
    run_specification = state["run"]
    run_signature = state["run_signature"]
    done_path = run_dir / "done.json"
    model.load_state_dict(state["best_model_state"])
    write_best_weights(run_dir, state, experiment)
    pd.DataFrame(state["history"]).to_csv(run_dir / "epochs.csv", index=False)
    validation_summary = export_rankings(
        network,
        experiment.validation,
        run_dir,
        experiment.lookup,
        experiment.device,
        experiment.batch_size,
        experiment.users_per_block,
    )
    summary = {
        **run_specification,
        "run_signature": run_signature,
        "best_validation_ndcg_at_10": state["best_score"],
        "best_epoch": state["best_epoch"],
        "epochs_completed": state["next_epoch"],
        "training_seconds": state["elapsed_seconds"],
        "parameter_count": state["parameter_count"],
        "peak_memory_bytes": state["peak_memory_bytes"],
        **{
            f"validation_{name}": value
            for name, value in validation_summary.items()
        },
        "best_checkpoint": str(best_path.relative_to(experiment.output_dir)),
        "last_checkpoint": str(last_path.relative_to(experiment.output_dir)),
        "validation_candidates": str(
            (run_dir / "validation_candidates.npz").relative_to(
                experiment.output_dir
            )
        ),
        "validation_per_user": str(
            (run_dir / "validation_per_user.csv").relative_to(
                experiment.output_dir
            )
        ),
    }
    write_json(done_path, summary)
    return summary


def run_training(
    model_name: str,
    config_id: str,
    hyperparameters: dict,
    seed: int,
    experiment: Experiment,
) -> dict:
    """Train or resume one run and export its best checkpoint."""
    run_dir = experiment.output_dir / model_name / config_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / checkpoint_filename(
        model_name, config_id, seed, "best"
    )
    last_path = run_dir / checkpoint_filename(
        model_name, config_id, seed, "last"
    )
    run_specification = {
        "model_name": model_name,
        "config_id": config_id,
        "run_id": f"{model_name}_{config_id}_seed{seed}",
        "hyperparameters": hyperparameters,
        "seed": seed,
        "experiment_signature": experiment.signature,
    }
    run_signature = hash_json(run_specification)
    done_path = run_dir / "done.json"
    if done_path.exists():
        return read_completed_run(run_dir, best_path, last_path, run_signature)
    seed_training(seed)
    model = create_model(
        model_name,
        hyperparameters,
        seed,
        experiment.metadata,
        experiment.device,
    )
    network = parallelize(model, experiment.gpu_ids)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparameters["learning_rate"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    state = load_training_state(
        model,
        optimizer,
        experiment,
        run_specification,
        run_signature,
        run_dir,
        last_path,
    )
    try:
        while (
            state["next_epoch"] < PROTOCOL["max_epochs"]
            and state["bad_epochs"] < PROTOCOL["patience"]
        ):
            complete_epoch(
                model,
                network,
                optimizer,
                state,
                experiment,
                run_dir,
                last_path,
            )
        return export_completed_run(
            model,
            network,
            experiment,
            state,
            run_dir,
            best_path,
            last_path,
        )
    finally:
        del optimizer, network, model, state
        gc.collect()
        torch.cuda.empty_cache()
