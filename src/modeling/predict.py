from pathlib import Path

import numpy as np
import pandas as pd
import torch
from recsys.config.settings import (
    EVAL_BATCH_SIZE,
    EVAL_USERS_PER_BLOCK,
    PROTOCOL,
)
from recsys.data.features import assemble_features
from recsys.experiments.artifacts import write_json


def score_catalog(
    network: torch.nn.Module,
    context: dict,
    start: int,
    stop: int,
    lookup: dict[str, np.ndarray],
    device: str,
    batch_size: int,
) -> np.ndarray:
    """Score one block of users against every catalog item."""
    catalog = context["catalog"]
    block_users = context["users"][start:stop]
    features = assemble_features(
        np.repeat(block_users, len(catalog)),
        np.tile(catalog, len(block_users)),
        np.repeat(context["history"][start:stop], len(catalog), axis=0),
        np.repeat(context["lengths"][start:stop], len(catalog)),
        lookup,
    )
    scores = np.empty(len(features), dtype=np.float32)
    for offset in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[offset : offset + batch_size]).to(
            device
        )
        predictions = network(batch).reshape(-1)
        scores[offset : offset + len(batch)] = predictions.cpu().numpy()
    scores = scores.reshape(len(block_users), len(catalog))
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite model scores during ranking.")
    return scores


def rank_user(
    user_id: int,
    catalog: np.ndarray,
    scores: np.ndarray,
    seen: np.ndarray,
    relevant: list[int],
    discounts: np.ndarray,
    candidate_count: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Order eligible films and measure hits against one user's targets."""
    eligible = ~np.isin(catalog, seen)
    items = catalog[eligible]
    values = scores[eligible]
    if len(items) < candidate_count:
        raise ValueError(
            "Too few eligible films for the fixed candidate pool."
        )
    order = np.lexsort((items, -values))[:candidate_count]
    ranked_items = items[order]
    ranked_scores = values[order]
    hits = np.isin(ranked_items, relevant)
    top_hits = hits[: PROTOCOL["top_k"]]
    ideal_dcg = discounts[: min(PROTOCOL["top_k"], len(relevant))].sum()
    metrics = {
        "user_id": int(user_id),
        "ndcg_at_10": float((top_hits * discounts).sum() / ideal_dcg),
        "recall_at_10": float(top_hits.sum() / len(relevant)),
        "recall_at_200": float(hits.sum() / len(relevant)),
        "relevant_count": len(relevant),
    }

    return ranked_items, ranked_scores, metrics


def rank_evaluation_users(
    network: torch.nn.Module,
    context: dict,
    lookup: dict[str, np.ndarray],
    device: str,
    batch_size: int = EVAL_BATCH_SIZE,
    users_per_block: int = EVAL_USERS_PER_BLOCK,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Rank eligible films and return per-user metrics and candidates."""
    network.eval()
    catalog = context["catalog"]
    users = context["users"]
    candidate_count = PROTOCOL["candidate_count"]
    candidate_items = np.empty((len(users), candidate_count), dtype=np.int64)
    candidate_scores = np.empty(
        (len(users), candidate_count), dtype=np.float32
    )
    rows = []
    discounts = 1.0 / np.log2(np.arange(2, PROTOCOL["top_k"] + 2))
    with torch.inference_mode():
        for start in range(0, len(users), users_per_block):
            stop = min(start + users_per_block, len(users))
            block_users = users[start:stop]
            scores = score_catalog(
                network, context, start, stop, lookup, device, batch_size
            )
            for local_index, user_id in enumerate(block_users):
                ranked_items, ranked_scores, metrics = rank_user(
                    int(user_id),
                    catalog,
                    scores[local_index],
                    context["seen"][int(user_id)],
                    context["relevant"][int(user_id)],
                    discounts,
                    candidate_count,
                )
                rows.append(metrics)
                index = start + local_index
                candidate_items[index] = ranked_items
                candidate_scores[index] = ranked_scores
    return pd.DataFrame(rows), {
        "user_ids": users.copy(),
        "movie_ids": candidate_items,
        "scores": candidate_scores,
    }


def summarize_metrics(metrics: pd.DataFrame) -> dict[str, float]:
    """Return macro-averaged ranking metrics for an evaluation cohort."""
    names = ["ndcg_at_10", "recall_at_10", "recall_at_200"]
    return {name: float(metrics[name].mean()) for name in names}


def export_rankings(
    network: torch.nn.Module,
    context: dict,
    run_dir: Path,
    lookup: dict[str, np.ndarray],
    device: str,
    batch_size: int = EVAL_BATCH_SIZE,
    users_per_block: int = EVAL_USERS_PER_BLOCK,
) -> dict[str, float]:
    """Export full-catalog metrics and candidates for a checkpoint."""
    metrics, candidates = rank_evaluation_users(
        network, context, lookup, device, batch_size, users_per_block
    )
    period = context["period"]
    metrics.to_csv(run_dir / f"{period}_per_user.csv", index=False)
    np.savez_compressed(run_dir / f"{period}_candidates.npz", **candidates)
    summary = summarize_metrics(metrics)
    write_json(run_dir / f"{period}_metrics.json", summary)
    return summary
