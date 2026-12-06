"""Run ty and Ruff over the tracked Python sources in this checkout."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app",
        action="store_true",
        help="check the core, Pages, and plugins",
    )
    args = parser.parse_args()

    plugins = ROOT / "plugins"
    repos = [
        ROOT,
        ROOT / "pages",
        *(plugins.iterdir() if plugins.is_dir() else ()),
    ]
    if not args.app:
        repos.append(ROOT / "research")
    sources: set[Path] = set()
    for repo in repos:
        if not (repo / ".git").exists():
            continue
        files = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "*.py", "*.pyi", "*.ipynb"],
            cwd=repo,
        )
        sources.update(
            (repo / os.fsdecode(name)).relative_to(ROOT)
            for name in files.split(b"\0")
            if name and (repo / os.fsdecode(name)).is_file()
        )

    files = sorted(sources)
    python = [path for path in files if path.suffix != ".ipynb"]
    ty = subprocess.run(
        [
            "ty",
            "check",
            "--python",
            sys.executable,
            "--output-format",
            "concise",
            *python,
        ],
        cwd=ROOT,
        check=False,
    )
    ruff = subprocess.run(
        ["ruff", "check", "--output-format", "concise", *files],
        cwd=ROOT,
        check=False,
    )
    return ty.returncode or ruff.returncode


if __name__ == "__main__":
    raise SystemExit(main())
