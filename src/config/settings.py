import itertools
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
PROTOCOL = json.loads(
    (CONFIG_DIR / "protocol.json").read_text(encoding="utf-8")
)
EXPECTED_DATA_HASHES = json.loads(
    (CONFIG_DIR / "expected_data_hashes.json").read_text(encoding="utf-8")
)
EVAL_BATCH_SIZE = 8192
EVAL_USERS_PER_BLOCK = 8


def default_data_dir(root: Path) -> Path:
    """Locate the MovieLens input directory."""
    legacy = root / "ml-1m"
    return legacy if legacy.is_dir() else root / "data" / "raw" / "ml-1m"


def default_output_dir(root: Path) -> Path:
    """Use the existing v3 series or the standard models directory."""
    legacy = root / "results" / PROTOCOL["version"]
    return legacy if legacy.is_dir() else root / "models" / PROTOCOL["version"]


def configuration_id(hyperparameters: dict) -> str:
    """Encode the complete grid configuration in a readable identifier."""
    hidden = "x".join(map(str, hyperparameters["dnn_hidden_units"]))
    return (
        f"emb{hyperparameters['embedding_dim']}_mlp{hidden}_"
        f"lr{hyperparameters['learning_rate']:.0e}_"
        f"reg{hyperparameters['embedding_l2']:.0e}"
    )


def create_configurations() -> dict[str, dict]:
    """Return the shared grid of model configurations."""
    configurations = {}
    for (
        embedding_dim,
        hidden_units,
        learning_rate,
        embedding_l2,
    ) in itertools.product(
        PROTOCOL["embedding_dims"],
        PROTOCOL["dnn_hidden_units_grid"],
        PROTOCOL["learning_rates"],
        PROTOCOL["embedding_l2"],
    ):
        parameters = {
            "embedding_dim": embedding_dim,
            "dnn_hidden_units": hidden_units,
            "learning_rate": learning_rate,
            "embedding_l2": embedding_l2,
        }
        configurations[configuration_id(parameters)] = parameters
    return configurations
