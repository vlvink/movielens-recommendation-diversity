from pathlib import Path

import torch
from deepctr_torch.models import DCN, DIN, DeepFM
from recsys.config.settings import PROTOCOL
from recsys.data.features import create_feature_columns


def create_model(
    model_name: str,
    hyperparameters: dict,
    seed: int,
    metadata: dict,
    device: str,
) -> torch.nn.Module:
    """Build a library model with the selected v3 hyperparameters."""
    columns = create_feature_columns(
        metadata, hyperparameters["embedding_dim"]
    )
    common = {
        "dnn_feature_columns": columns,
        "dnn_hidden_units": tuple(hyperparameters["dnn_hidden_units"]),
        "dnn_activation": "relu",
        "dnn_dropout": PROTOCOL["dropout"],
        "dnn_use_bn": False,
        "l2_reg_dnn": 0.0,
        "l2_reg_embedding": hyperparameters["embedding_l2"],
        "init_std": PROTOCOL["init_std"],
        "seed": seed,
        "task": "binary",
        "device": device,
        "gpus": None,
    }
    if model_name == "deepfm":
        return DeepFM(
            linear_feature_columns=columns,
            use_fm=True,
            l2_reg_linear=0.0,
            **common,
        )
    if model_name == "dcn_m":
        return DCN(
            linear_feature_columns=columns,
            cross_parameterization="matrix",
            cross_num=2,
            l2_reg_linear=0.0,
            l2_reg_cross=0.0,
            **common,
        )
    if model_name == "din":
        return DIN(
            history_feature_list=["movie_id"],
            att_hidden_size=(64, 32),
            att_activation="Dice",
            att_weight_normalization=False,
            **common,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def parallelize(model: torch.nn.Module, gpu_ids: list[int]) -> torch.nn.Module:
    """Wrap a library model for the configured CUDA devices."""
    if len(gpu_ids) < 2:
        return model
    return torch.nn.DataParallel(
        model, device_ids=gpu_ids, output_device=gpu_ids[0]
    )


def load_trained_model(
    checkpoint_path: Path, device: str = "cpu"
) -> tuple[torch.nn.Module, dict]:
    """Restore a model from its weights and feature metadata."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if checkpoint["protocol"] != PROTOCOL:
        raise ValueError(
            "Use the protocol and source saved with this checkpoint."
        )
    model = create_model(
        checkpoint["model_name"],
        checkpoint["hyperparameters"],
        checkpoint["seed"],
        checkpoint["feature_metadata"],
        device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
