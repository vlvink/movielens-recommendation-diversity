import json
import logging
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from recsys.config.settings import PROTOCOL
from recsys.experiments.artifacts import (
    hash_file,
    hash_json,
    read_json,
    write_json,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_tables(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load MovieLens tables and assign the shared chronological split."""
    ratings = pd.read_csv(
        data_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype=np.int64,
    )
    ratings["row_id"] = np.arange(len(ratings))
    ratings = ratings.sort_values(
        ["timestamp", "user_id", "movie_id"], kind="stable"
    ).reset_index(drop=True)
    ratings["split"] = np.select(
        [
            ratings.timestamp <= PROTOCOL["train_cutoff"],
            ratings.timestamp <= PROTOCOL["validation_cutoff"],
        ],
        ["train", "validation"],
        default="test",
    )
    users = pd.read_csv(
        data_dir / "users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        dtype={"zip_code": str},
    )
    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)$")[0].astype(int)
    return ratings, users, movies


def create_feature_metadata(
    ratings: pd.DataFrame, users: pd.DataFrame, movies: pd.DataFrame
) -> dict:
    """Describe feature vocabularies and scaling fitted on training data."""
    train = ratings[ratings.split == "train"]
    train_users = users[users.user_id.isin(train.user_id)]
    train_movies = movies[movies.movie_id.isin(train.movie_id)]
    categories = {
        "user_id": sorted(map(int, train.user_id.unique())),
        "movie_id": sorted(map(int, train.movie_id.unique())),
        "gender": sorted(train_users.gender.unique().tolist()),
        "age": sorted(map(int, train_users.age.unique())),
        "occupation": sorted(map(int, train_users.occupation.unique())),
        "genres": sorted(
            {g for value in train_movies.genres for g in value.split("|")}
        ),
    }
    return {
        "categories": categories,
        "year_min": int(train_movies.year.min()),
        "year_max": int(train_movies.year.max()),
        "max_genres": int(train_movies.genres.str.count(r"\|").max() + 1),
        "history_length": PROTOCOL["history_length"],
        "padding_and_unknown_code": 0,
    }


def create_lookup_tables(
    users: pd.DataFrame, movies: pd.DataFrame, metadata: dict
) -> dict[str, np.ndarray]:
    """Create encoded user and item lookups from saved vocabularies."""
    mappings = {
        name: {value: index + 1 for index, value in enumerate(values)}
        for name, values in metadata["categories"].items()
    }
    user_table = np.zeros((int(users.user_id.max()) + 1, 4), dtype=np.int32)
    for row in users.itertuples(index=False):
        if row.user_id in mappings["user_id"]:
            user_table[row.user_id] = [
                mappings["user_id"][row.user_id],
                mappings["gender"].get(row.gender, 0),
                mappings["age"].get(row.age, 0),
                mappings["occupation"].get(row.occupation, 0),
            ]
    item_codes = np.zeros(int(movies.movie_id.max()) + 1, dtype=np.int32)
    years = np.zeros(len(item_codes), dtype=np.float32)
    genres = np.zeros(
        (len(item_codes), metadata["max_genres"]), dtype=np.int32
    )
    for row in movies.itertuples(index=False):
        if row.movie_id in mappings["movie_id"]:
            item_codes[row.movie_id] = mappings["movie_id"][row.movie_id]
            years[row.movie_id] = (row.year - metadata["year_min"]) / (
                metadata["year_max"] - metadata["year_min"]
            )
            tokens = [
                mappings["genres"][value] for value in row.genres.split("|")
            ]
            genres[row.movie_id, : len(tokens)] = tokens
    return {
        "users": user_table,
        "item_codes": item_codes,
        "years": years,
        "genres": genres,
    }


def generate_training_anchors(
    ratings: pd.DataFrame, lookup: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Build timestamp-safe positive anchors, histories and fixed negatives."""
    train = ratings[ratings.split == "train"]
    events = train[
        ["user_id", "movie_id", "rating", "timestamp", "row_id"]
    ].to_numpy()
    positive_count = int(
        (train.rating >= PROTOCOL["positive_threshold"]).sum()
    )
    arrays = {
        "users": np.empty(positive_count, dtype=np.int32),
        "items": np.empty(
            (positive_count, 1 + PROTOCOL["negative_count"]), dtype=np.int32
        ),
        "history": np.zeros(
            (positive_count, PROTOCOL["history_length"]), dtype=np.int32
        ),
        "lengths": np.zeros(positive_count, dtype=np.int32),
        "timestamps": np.empty(positive_count, dtype=np.int64),
        "row_ids": np.empty(positive_count, dtype=np.int64),
    }
    available = np.zeros(len(lookup["item_codes"]), dtype=bool)
    seen = defaultdict(set)
    histories = defaultdict(deque)
    rng = np.random.Generator(np.random.PCG64(PROTOCOL["negative_seed"]))
    starts = np.r_[0, np.flatnonzero(np.diff(events[:, 3])) + 1, len(events)]
    count = 0
    for start, stop in tqdm(
        zip(starts[:-1], starts[1:]),
        total=len(starts) - 1,
        desc="Prepare histories and negatives",
        disable=None,
    ):
        group = events[start:stop]
        for user_id, movie_id, _, _, _ in group:
            available[movie_id] = True
            seen[user_id].add(int(movie_id))
        for user_id, movie_id, rating, timestamp, row_id in group:
            if rating < PROTOCOL["positive_threshold"]:
                continue
            eligible = available.copy()
            eligible[list(seen[user_id])] = False
            pool = np.flatnonzero(eligible)
            if len(pool) < PROTOCOL["negative_count"]:
                continue
            negatives = rng.choice(
                pool, size=PROTOCOL["negative_count"], replace=False
            )
            history = list(histories[user_id])
            arrays["users"][count] = user_id
            arrays["items"][count] = np.r_[movie_id, negatives]
            arrays["history"][count, : len(history)] = history
            arrays["lengths"][count] = len(history)
            arrays["timestamps"][count] = timestamp
            arrays["row_ids"][count] = row_id
            count += 1
        for user_id, movie_id, rating, _, _ in group:
            if rating >= PROTOCOL["positive_threshold"]:
                history = histories[user_id]
                history.append(int(lookup["item_codes"][movie_id]))
                if len(history) > PROTOCOL["history_length"]:
                    history.popleft()
    return {name: value[:count] for name, value in arrays.items()}


def prepare_common_data(
    data_dir: Path,
    common_dir: Path,
    data_hashes: dict[str, str],
    code_hash: str,
) -> tuple[pd.DataFrame, dict, dict, dict, str]:
    """Load or create shared training artifacts with matching provenance."""
    ratings, users, movies = load_tables(data_dir)
    metadata = create_feature_metadata(ratings, users, movies)
    lookup = create_lookup_tables(users, movies, metadata)
    specification = {
        "protocol": PROTOCOL,
        "data_hashes": data_hashes,
        "code_hash": code_hash,
        "features": metadata,
    }
    signature = hash_json(specification)
    manifest_path = common_dir / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["signature"] != signature:
            raise ValueError(
                "Shared data signature differs. Select a new output directory."
            )
        for name, digest in manifest["files"].items():
            if hash_file(common_dir / name) != digest:
                raise ValueError(
                    f"Shared artifact is missing or changed: {name}"
                )
    else:
        anchors = generate_training_anchors(ratings, lookup)
        for name, values in anchors.items():
            np.save(
                common_dir / f"train_{name}.npy", values, allow_pickle=False
            )
        ratings[
            ["row_id", "user_id", "movie_id", "timestamp", "split"]
        ].to_csv(common_dir / "split.csv", index=False)
        write_json(common_dir / "features.json", metadata)
        write_json(common_dir / "protocol.json", PROTOCOL)
        artifact_names = [f"train_{name}.npy" for name in anchors]
        artifact_names += ["split.csv", "features.json", "protocol.json"]
        manifest = {
            "signature": signature,
            "specification": specification,
            "files": {
                name: hash_file(common_dir / name) for name in artifact_names
            },
            "anchor_count": len(anchors["users"]),
            "training_rows": len(anchors["users"])
            * (1 + PROTOCOL["negative_count"]),
            "split_counts": {
                str(k): int(v) for k, v in ratings.split.value_counts().items()
            },
        }
        write_json(manifest_path, manifest)
        del anchors
    names = ["users", "items", "history", "lengths", "timestamps", "row_ids"]
    anchors = {
        name: np.load(
            common_dir / f"train_{name}.npy", mmap_mode="r", allow_pickle=False
        )
        for name in names
    }
    logger.info(
        json.dumps(
            {
                "split_counts": manifest["split_counts"],
                "training_rows": manifest["training_rows"],
            },
            indent=2,
        )
    )
    return ratings, metadata, lookup, anchors, signature


def evaluation_targets(
    ratings: pd.DataFrame,
    period: str,
    catalog: np.ndarray,
) -> dict[int, list[int]]:
    """Collect relevant in-catalog films for eligible warm users."""
    train = ratings[ratings.split == "train"]
    counts = (
        train[train.rating >= PROTOCOL["positive_threshold"]]
        .groupby("user_id")
        .size()
    )
    warm_users = set(counts[counts >= PROTOCOL["min_train_positives"]].index)
    targets = ratings[
        (ratings.split == period)
        & (ratings.rating >= PROTOCOL["positive_threshold"])
        & ratings.movie_id.isin(catalog)
        & ratings.user_id.isin(warm_users)
    ]
    return {
        int(user_id): sorted(map(int, group.movie_id))
        for user_id, group in targets.groupby("user_id", sort=True)
    }


def evaluation_histories(
    past: pd.DataFrame,
    users: np.ndarray,
    catalog: np.ndarray,
    item_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the most recent eligible history for each evaluation user."""
    histories = np.zeros(
        (len(users), PROTOCOL["history_length"]), dtype=np.int32
    )
    lengths = np.zeros(len(users), dtype=np.int32)
    positive_past = past[
        (past.rating >= PROTOCOL["positive_threshold"])
        & past.movie_id.isin(catalog)
    ]
    positions = {int(user_id): index for index, user_id in enumerate(users)}
    for user_id, group in positive_past.groupby("user_id", sort=True):
        ordered = group.sort_values(["timestamp", "movie_id"], kind="stable")
        items = ordered.movie_id.to_numpy()[-PROTOCOL["history_length"] :]
        index = positions[int(user_id)]
        histories[index, : len(items)] = item_codes[items]
        lengths[index] = len(items)
    return histories, lengths


def create_evaluation_context(
    period: str,
    ratings: pd.DataFrame,
    metadata: dict,
    lookup: dict[str, np.ndarray],
    common_dir: Path,
) -> dict:
    """Build a fixed-history evaluation cohort for a holdout period."""
    if period not in {"validation", "test"}:
        raise ValueError("Evaluation period must be validation or test.")
    cutoff = (
        PROTOCOL["train_cutoff"]
        if period == "validation"
        else PROTOCOL["validation_cutoff"]
    )
    catalog = np.asarray(metadata["categories"]["movie_id"], dtype=np.int64)
    relevant = evaluation_targets(ratings, period, catalog)
    users = np.asarray(sorted(relevant), dtype=np.int64)
    past = ratings[(ratings.timestamp <= cutoff) & ratings.user_id.isin(users)]
    seen = {
        int(user_id): group.movie_id.to_numpy(dtype=np.int64)
        for user_id, group in past.groupby("user_id", sort=True)
    }
    histories, lengths = evaluation_histories(
        past, users, catalog, lookup["item_codes"]
    )
    context = {
        "period": period,
        "catalog": catalog,
        "users": users,
        "history": histories,
        "lengths": lengths,
        "seen": seen,
        "relevant": relevant,
    }
    write_json(
        common_dir / f"{period}_cohort.json",
        {
            "period": period,
            "cutoff": cutoff,
            "users": users.tolist(),
            "relevant": {str(key): value for key, value in relevant.items()},
            "seen": {str(key): value.tolist() for key, value in seen.items()},
        },
    )
    np.savez_compressed(
        common_dir / f"{period}_histories.npz",
        users=users,
        history=histories,
        lengths=lengths,
    )
    logger.info(f"{period}: {len(users)} users; {len(catalog)} catalog items")
    return context
