import argparse
import fcntl
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from recsys.config.settings import PROTOCOL, default_output_dir


def stage_snapshot(source: Path, destination: Path) -> None:
    """Hard-link weights and arrays and copy the remaining snapshot files."""
    source = source.expanduser().resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not source.is_dir() or destination.resolve().is_relative_to(source):
        raise ValueError(
            "Choose a source directory and a separate destination."
        )
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        lock_path = source / ".training.lock"
        if lock_path.is_symlink():
            raise ValueError(f"Cannot stage a symbolic link: {lock_path}")
        if lock_path.exists():
            lock = stack.enter_context(lock_path.open("rb"))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("The training series is in use.") from error
        temp = stack.enter_context(TemporaryDirectory(dir=destination.parent))
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        for path in source.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Cannot stage a symbolic link: {path}")
            target = staged / path.relative_to(source)
            if path.is_dir():
                target.mkdir(exist_ok=True)
            elif path.name != ".training.lock":
                if path.suffix in {".pt", ".npy"}:
                    os.link(path, target)
                else:
                    shutil.copy2(path, target)
        staged.rename(destination)


def main() -> None:
    """Create a separate snapshot for test inference."""
    root = Path.cwd()
    parser = argparse.ArgumentParser(
        description="Stage a training snapshot for inference."
    )
    parser.add_argument(
        "--source", type=Path, default=default_output_dir(root)
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=root / "models" / "snapshots" / PROTOCOL["version"],
    )
    args = parser.parse_args()
    stage_snapshot(args.source, args.destination)
