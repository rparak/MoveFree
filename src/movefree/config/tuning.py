"""Configuration schema of a tuning run (``configs/tuning/*.yaml``).

A tuning run trains and analyzes one model per setting and seed: the settings
are a base training config with some values fixed and with every combination
of the values of a grid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

Value = bool | int | float | str
"""A value that a tuning run puts into a training config; a YAML boolean stays a boolean."""

_KEY = re.compile(r"[a-z_]+(\.[a-z_]+)*")


def _require_key(key: str) -> None:
    """Refuses what is not the dotted name of a value of a training config."""
    if not _KEY.fullmatch(key):
        raise ValueError(
            f"key must be the dotted name of a value of the training config, such as "
            f"cvae.beta, got {key!r}"
        )


@dataclass(frozen=True)
class FixedValue:
    """One value of the base training config that every setting of a tuning run changes.

    Attributes:
        key: Dotted name of the value in the training config, for example
            ``cvae.beta``; it must exist in the base config.
        value: The value.
    """

    key: str
    value: Value

    def __post_init__(self) -> None:
        _require_key(self.key)


@dataclass(frozen=True)
class GridAxis:
    """One value of the training config that a tuning run varies.

    Attributes:
        key: Dotted name of the value in the training config; it must exist
            in the base config.
        values: The values that are tried, at least one and none twice.
    """

    key: str
    values: tuple[Value, ...]

    def __post_init__(self) -> None:
        _require_key(self.key)
        if not self.values or len(set(self.values)) != len(self.values):
            raise ValueError(
                f"values of {self.key} must list at least one value and none twice, "
                f"got {list(self.values)}"
            )


@dataclass(frozen=True)
class TuningConfig:
    """Which models a tuning run trains and analyzes.

    Attributes:
        base: The training config that every setting starts from, as a path
            relative to ``configs/``.
        analysis: Model analysis config of the analysis of every trained
            model, relative to ``configs/``.
        fixed: Values that every setting changes in the base config.
        grid: The values that are varied; the settings are every combination
            of the values of the axes.
        settings: Settings that are named one by one instead of a grid, for
            points that are no product: each lists the values that it changes
            in the base config, and all of them change the same keys. Empty
            with a grid. With neither there is one setting, the base config
            with the fixed values.
        seeds: Training seeds; every setting is trained once with each. They
            replace the seed of the base config.
    """

    base: Path
    analysis: Path
    fixed: tuple[FixedValue, ...]
    grid: tuple[GridAxis, ...]
    seeds: tuple[int, ...]
    settings: tuple[tuple[FixedValue, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.grid and self.settings:
            raise ValueError("settings are given by a grid or one by one, not both")
        varied = [tuple(value.key for value in setting) for setting in self.settings]
        if any(not keys or keys != varied[0] for keys in varied):
            raise ValueError(
                f"every setting must change the same keys, in the same order, and at least "
                f"one; got {varied}"
            )
        points = [tuple(value.value for value in setting) for setting in self.settings]
        if len(set(points)) != len(points):
            raise ValueError(f"a setting is listed once, got {points}")
        keys = [entry.key for entry in (*self.fixed, *self.grid)] + list(
            varied[0] if varied else ()
        )
        if len(set(keys)) != len(keys) or "seed" in keys:
            raise ValueError(
                f"a value is fixed or varied once, and the seed through seeds only; got the "
                f"keys {keys}"
            )
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError(
                f"seeds must list at least one seed, none twice and none negative, "
                f"got {list(self.seeds)}"
            )
