import shutil
from pathlib import Path


def source_files() -> dict[str, Path]:
    """Collect source and protocol files under stable relative paths."""
    package = Path(__file__).resolve().parents[1]
    paths = [*package.rglob("*.py"), *(package / "config").glob("*.json")]
    return {
        str(Path("src") / path.relative_to(package)): path
        for path in sorted(paths)
    }


def save_sources(files: dict[str, Path], output_dir: Path) -> None:
    """Archive the source and build metadata for a training series."""
    root = Path(__file__).resolve().parents[2]
    targets = dict(files)
    if (root / "src" / "experiments" / "provenance.py").is_file():
        for name in (
            ".python-version",
            "pyproject.toml",
            "uv.lock",
            "README.md",
        ):
            targets[name] = root / name
    else:
        targets = {
            str(Path("recsys") / Path(name).relative_to("src")): source
            for name, source in files.items()
        }
    for name, source in targets.items():
        target = output_dir / name
        if source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
