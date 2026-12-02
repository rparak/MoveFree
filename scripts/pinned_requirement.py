"""Prints the exact requirement that ``pyproject.toml`` pins for a package.

CI installs the CPU-only build of PyTorch from another index before it
installs MoveFree. It asks this script for the requirement, so that the
version is named in ``pyproject.toml`` only. The script uses the standard
library alone, since it runs before anything is installed.

Usage:
    python scripts/pinned_requirement.py torch
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_FILE = "pyproject.toml"


class PinError(RuntimeError):
    """Raised when a package is not pinned to one exact version."""


def pinned_requirement(pyproject: Path, package: str) -> str:
    """Finds the requirement of a package among the dependencies of the project.

    Args:
        pyproject: Path of the ``pyproject.toml``.
        package: Name of the package.

    Returns:
        The requirement as it is written, for example ``torch==2.15.0``.

    Raises:
        PinError: If the project does not depend on the package, names it more
            than once, or does not pin it to one exact version with ``==``.
    """
    with Path(pyproject).open("rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    named = re.compile(rf"{re.escape(package)}(?![A-Za-z0-9._-])", re.IGNORECASE)
    found = [requirement for requirement in dependencies if named.match(requirement)]
    if len(found) != 1:
        raise PinError(
            f"{pyproject} names {package!r} in {len(found)} of its dependencies, expected 1"
        )
    if not re.fullmatch(rf"{re.escape(package)}==[0-9]+(\.[0-9]+)*", found[0], re.IGNORECASE):
        raise PinError(f"{pyproject} does not pin {package!r} to one exact version: {found[0]!r}")
    return found[0]


def main(arguments: list[str] | None = None) -> int:
    """Prints the pinned requirement of the package named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("package", help="name of the package, for example torch")
    args = parser.parse_args(arguments)
    try:
        print(pinned_requirement(REPO_ROOT / PYPROJECT_FILE, args.package))
    except PinError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
