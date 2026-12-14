"""Every config of configs/ loads with the schema its header names and is in the index."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import movefree.config
from movefree.config import load_config

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
ALL_CONFIGS = sorted(CONFIGS.rglob("*.yaml"))
SCHEMA = re.compile(r"Schema: movefree\.config\.(\w+)")
# The index names a folder of configs by a pattern.
FOLDER_PATTERN = "training/final/*.yaml"


def relative(path: Path) -> str:
    return path.relative_to(CONFIGS).as_posix()


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=relative)
def test_config_loads_with_the_schema_its_header_names(path: Path) -> None:
    named = SCHEMA.search(path.read_text(encoding="utf-8"))

    assert named is not None, f"{relative(path)} names no schema"
    load_config(path, getattr(movefree.config, named.group(1)))


def test_index_lists_every_config_and_no_other() -> None:
    index = (CONFIGS / "README.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"`([\w/*.]+\.yaml)`", index.split("| Config |", 1)[1]))
    present = {relative(path) for path in ALL_CONFIGS}
    folder = {name for name in present if Path(name).match(FOLDER_PATTERN)}

    assert FOLDER_PATTERN in listed and folder
    assert listed - {FOLDER_PATTERN} == present - folder
