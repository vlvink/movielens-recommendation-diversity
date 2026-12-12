import argparse
import logging
from pathlib import Path

from recsys.config.settings import (
    PROTOCOL,
    create_configurations,
    default_data_dir,
    default_output_dir,
)


def main(root: Path | None = None) -> None:
    """Run training or evaluate saved checkpoints from the command line."""
    root = Path.cwd() if root is None else root
    parser = argparse.ArgumentParser(
        description="Train or evaluate MovieLens 1M base recommenders."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=default_data_dir(root)
    )
    parser.add_argument(
        "--output-dir", type=Path, default=default_output_dir(root)
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--models", nargs="+", choices=PROTOCOL["models"])
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=PROTOCOL["training_seeds"]
    )
    parser.add_argument(
        "--configs", nargs="+", choices=list(create_configurations())
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate saved weights instead of training.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from recsys.experiments.run import run_experiment

    run_experiment(
        args.data_dir,
        args.output_dir,
        args.gpus,
        args.models,
        args.configs,
        args.seeds,
        train=not args.evaluate_test,
        evaluate_test=args.evaluate_test,
    )
