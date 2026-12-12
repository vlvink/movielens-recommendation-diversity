import numpy as np
import torch
from deepctr_torch.inputs import DenseFeat, SparseFeat, VarLenSparseFeat
from recsys.config.settings import PROTOCOL


def create_feature_columns(metadata: dict, embedding_dim: int) -> list:
    """Define the common DeepCTR-Torch feature schema."""
    categories = metadata["categories"]
    columns = [
        SparseFeat(
            name, len(categories[name]) + 1, embedding_dim=embedding_dim
        )
        for name in ["user_id", "movie_id", "gender", "age", "occupation"]
    ]
    columns += [
        DenseFeat("year", 1),
        VarLenSparseFeat(
            SparseFeat(
                "genres",
                len(categories["genres"]) + 1,
                embedding_dim=embedding_dim,
            ),
            maxlen=metadata["max_genres"],
            combiner="mean",
        ),
        VarLenSparseFeat(
            SparseFeat(
                "hist_movie_id",
                len(categories["movie_id"]) + 1,
                embedding_dim=embedding_dim,
                embedding_name="movie_id",
            ),
            maxlen=metadata["history_length"],
            combiner="mean",
            length_name="hist_length",
        ),
    ]
    return columns


def assemble_features(
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    histories: np.ndarray,
    lengths: np.ndarray,
    lookup: dict[str, np.ndarray],
) -> np.ndarray:
    """Assemble a batch in the common library feature order."""
    user_values = lookup["users"][user_ids]
    return np.concatenate(
        [
            user_values[:, :1],
            lookup["item_codes"][movie_ids, None],
            user_values[:, 1:],
            lookup["years"][movie_ids, None],
            lookup["genres"][movie_ids],
            histories,
            lengths[:, None],
        ],
        axis=1,
    ).astype(np.float32, copy=False)


def training_batch(
    row_indices: np.ndarray,
    anchors: dict[str, np.ndarray],
    lookup: dict[str, np.ndarray],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize selected training examples and their binary labels."""
    anchor_indices, offsets = np.divmod(
        row_indices, 1 + PROTOCOL["negative_count"]
    )
    user_ids = anchors["users"][anchor_indices]
    movie_ids = anchors["items"][anchor_indices, offsets]
    features = assemble_features(
        user_ids,
        movie_ids,
        anchors["history"][anchor_indices],
        anchors["lengths"][anchor_indices],
        lookup,
    )
    labels = (offsets == 0).astype(np.float32)
    return torch.from_numpy(features).to(device), torch.from_numpy(labels).to(
        device
    )
