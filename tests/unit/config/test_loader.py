"""Tests of the strict YAML-to-dataclass loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest
import yaml

from movefree.config import (
    CollisionConfig,
    ConfigError,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
    load_config,
    load_yaml,
    to_data,
)


@dataclass(frozen=True)
class Inner:
    label: str
    gain: float

    def __post_init__(self) -> None:
        if self.gain <= 0.0:
            raise ValueError(f"gain must be positive, got {self.gain}")


@dataclass(frozen=True)
class Outer:
    count: int
    enabled: bool
    ratio: float
    path: Path
    mode: Literal["fast", "full"]
    inner: Inner
    items: tuple[Inner, ...]
    span: tuple[float, float]
    seed: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


def valid_data() -> dict:
    return {
        "count": 3,
        "enabled": True,
        "ratio": 0.5,
        "path": "some/file.xml",
        "mode": "fast",
        "inner": {"label": "a", "gain": 1.0},
        "items": [{"label": "b", "gain": 2.0}, {"label": "c", "gain": 3}],
        "span": [0.0, 1],
    }


def test_valid_data_is_converted_to_typed_values() -> None:
    config = from_dict(Outer, valid_data())

    assert config.count == 3
    assert config.enabled is True
    assert config.path == Path("some/file.xml")
    assert config.mode == "fast"
    assert config.inner == Inner(label="a", gain=1.0)
    assert config.items == (Inner(label="b", gain=2.0), Inner(label="c", gain=3.0))
    assert config.span == (0.0, 1.0)
    assert config.seed is None
    assert config.tags == ()


def test_int_is_accepted_for_float_and_converted() -> None:
    config = from_dict(Outer, valid_data() | {"ratio": 2})

    assert config.ratio == 2.0
    assert isinstance(config.ratio, float)
    assert isinstance(config.items[1].gain, float)


def test_optional_and_default_fields_can_be_set() -> None:
    config = from_dict(Outer, valid_data() | {"seed": 7, "tags": ["x", "y"]})

    assert config.seed == 7
    assert config.tags == ("x", "y")


def test_unknown_key_at_top_level_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"<root>: unknown key\(s\) typo"):
        from_dict(Outer, valid_data() | {"typo": 1})


def test_unknown_key_in_nested_item_reports_its_location() -> None:
    data = valid_data()
    data["items"][1]["extra"] = 0

    with pytest.raises(ConfigError, match=r"items\[1\]: unknown key\(s\) extra"):
        from_dict(Outer, data)


def test_missing_key_is_rejected() -> None:
    data = valid_data()
    del data["count"]

    with pytest.raises(ConfigError, match=r"missing key\(s\) count"):
        from_dict(Outer, data)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("count", "3", "count: expected int, got str"),
        ("count", 3.0, "count: expected int, got float"),
        ("count", True, "count: expected int, got bool"),
        ("enabled", 1, "enabled: expected bool, got int"),
        ("ratio", "0.5", "ratio: expected float, got str"),
        ("ratio", False, "ratio: expected float, got bool"),
        ("ratio", None, "ratio: expected float, got null"),
        ("ratio", float("nan"), "ratio: expected a finite number"),
        ("ratio", float("inf"), "ratio: expected a finite number"),
        ("path", 5, "path: expected str, got int"),
        ("path", "", "path: path must not be empty"),
        ("mode", "slow", "mode: expected one of 'fast', 'full', got 'slow'"),
        ("inner", [1, 2], "inner: expected a mapping, got list"),
        ("items", {"label": "b"}, "items: expected a sequence, got dict"),
        ("items", [{"label": 1, "gain": 1.0}], r"items\[0\].label: expected str, got int"),
        ("span", [0.0], r"span: expected a sequence of 2 item\(s\), got 1"),
        ("span", [0.0, "x"], r"span\[1\]: expected float, got str"),
        ("seed", "7", "seed: expected int, got str"),
        ("tags", ["x", 2], r"tags\[1\]: expected str, got int"),
    ],
)
def test_invalid_value_is_rejected(key: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(Outer, valid_data() | {key: value})


def test_null_is_rejected_for_a_union_without_none() -> None:
    @dataclass(frozen=True)
    class Schema:
        value: int | str

    assert from_dict(Schema, {"value": "a"}).value == "a"
    with pytest.raises(ConfigError, match="value: must not be null"):
        from_dict(Schema, {"value": None})
    with pytest.raises(
        ConfigError,
        match=r"value: no type of the union accepts 1.5 "
        r"\(expected int, got float; expected str, got float\)",
    ):
        from_dict(Schema, {"value": 1.5})


def test_explicit_null_is_accepted_for_an_optional_field() -> None:
    assert from_dict(Outer, valid_data() | {"seed": None}).seed is None


def test_literal_compares_the_type_as_well_as_the_value() -> None:
    @dataclass(frozen=True)
    class Schema:
        level: Literal[1, 2]

    assert from_dict(Schema, {"level": 1}).level == 1
    with pytest.raises(ConfigError, match="level: expected one of 1, 2, got True"):
        from_dict(Schema, {"level": True})
    with pytest.raises(ConfigError, match="level: expected one of 1, 2, got 1.0"):
        from_dict(Schema, {"level": 1.0})


def test_schema_validation_error_reports_its_location() -> None:
    data = valid_data()
    data["items"][0]["gain"] = -1.0

    with pytest.raises(ConfigError, match=r"items\[0\]: gain must be positive, got -1.0"):
        from_dict(Outer, data)


def test_error_message_starts_with_the_source() -> None:
    with pytest.raises(ConfigError, match=r"^robot\.yaml: count: expected int"):
        from_dict(Outer, valid_data() | {"count": "x"}, source="robot.yaml")


def test_non_string_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"unknown key\(s\) 1"):
        from_dict(Outer, valid_data() | {1: "x"})


def test_schema_must_be_a_dataclass_type() -> None:
    with pytest.raises(TypeError, match="is not a dataclass type"):
        from_dict(dict, {})


def test_unsupported_annotation_is_a_schema_error() -> None:
    @dataclass(frozen=True)
    class Schema:
        values: list[int]

    with pytest.raises(TypeError, match="unsupported annotation"):
        from_dict(Schema, {"values": [1]})


def test_load_config_reads_a_yaml_file(tmp_path: Path) -> None:
    path = tmp_path / "inner.yaml"
    path.write_text("label: a\ngain: 2\n", encoding="utf-8")

    assert load_config(path, Inner) == Inner(label="a", gain=2.0)


def test_load_config_names_the_file_in_errors(tmp_path: Path) -> None:
    path = tmp_path / "inner.yaml"
    path.write_text("label: a\ngain: 2\nextra: 1\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"inner\.yaml: <root>: unknown key\(s\) extra"):
        load_config(path, Inner)


def test_load_yaml_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("label: a\ngain: 1.0\ngain: 2.0\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"dup\.yaml: duplicate key 'gain' \(line 3\)"):
        load_yaml(path)


def test_load_yaml_rejects_nested_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("outer:\n  a: 1\n  a: 2\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="duplicate key 'a'"):
        load_yaml(path)


@pytest.mark.parametrize("text", ["- 1\n- 2\n", "just a string\n", ""])
def test_load_yaml_rejects_a_top_level_that_is_not_a_mapping(tmp_path: Path, text: str) -> None:
    path = tmp_path / "top.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="top level must be a mapping"):
        load_yaml(path)


def test_load_yaml_rejects_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("label: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"bad\.yaml: invalid YAML"):
        load_yaml(path)


def test_load_yaml_does_not_construct_python_objects(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.yaml"
    path.write_text("value: !!python/object/apply:os.getcwd []\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(path)


def test_load_yaml_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read file"):
        load_yaml(tmp_path / "missing.yaml")


@dataclass(frozen=True)
class FloatValue:
    value: float


@dataclass(frozen=True)
class IntValue:
    value: int


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1e-3", 1e-3),
        ("1E3", 1000.0),
        ("1.5e+2", 150.0),
        ("-.5", -0.5),
        ("+2.", 2.0),
        ("7", 7.0),
        ("-0.25", -0.25),
    ],
)
def test_decimal_and_exponent_notation_is_read_as_float(
    tmp_path: Path, text: str, expected: float
) -> None:
    path = tmp_path / "value.yaml"
    path.write_text(f"value: {text}\n", encoding="utf-8")

    assert load_config(path, FloatValue).value == expected


@pytest.mark.parametrize("text", ["1:30", "1_000", "0x1F", "0b11", "0o17", "'1.0'"])
def test_non_decimal_number_forms_are_not_numbers(tmp_path: Path, text: str) -> None:
    path = tmp_path / "value.yaml"
    path.write_text(f"value: {text}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="value: expected float, got str"):
        load_config(path, FloatValue)
    with pytest.raises(ConfigError, match="value: expected int, got str"):
        load_config(path, IntValue)


def test_leading_zero_is_not_read_as_octal(tmp_path: Path) -> None:
    path = tmp_path / "value.yaml"
    path.write_text("value: 010\n", encoding="utf-8")

    assert load_config(path, FloatValue).value == 10.0
    with pytest.raises(ConfigError, match="value: expected int, got float"):
        load_config(path, IntValue)


def test_number_too_large_for_a_float_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "value.yaml"
    path.write_text(f"value: {'9' * 400}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="value: number is too large for a float"):
        load_config(path, FloatValue)


def test_load_yaml_rejects_merge_keys(tmp_path: Path) -> None:
    path = tmp_path / "merge.yaml"
    path.write_text("base: &base {gain: 1.0}\nitem:\n  <<: *base\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"merge keys \(<<\) are not supported \(line 3\)"):
        load_yaml(path)


def test_load_yaml_rejects_a_mapping_tag_on_a_scalar(tmp_path: Path) -> None:
    path = tmp_path / "tag.yaml"
    path.write_text("value: !!map text\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(path)


def test_load_yaml_rejects_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "latin1.yaml"
    path.write_bytes(b"value: 1 # 180\xb0\n")

    with pytest.raises(ConfigError, match="cannot read file"):
        load_yaml(path)


def test_config_is_converted_back_to_plain_data() -> None:
    config = from_dict(Outer, valid_data() | {"seed": 7, "tags": ["x", "y"]})

    data = to_data(config)

    assert data == {
        "count": 3,
        "enabled": True,
        "ratio": 0.5,
        "path": "some/file.xml",
        "mode": "fast",
        "inner": {"label": "a", "gain": 1.0},
        "items": [{"label": "b", "gain": 2.0}, {"label": "c", "gain": 3.0}],
        "span": [0.0, 1.0],
        "seed": 7,
        "tags": ["x", "y"],
    }
    assert from_dict(Outer, data) == config
    # Plain data: both storage formats take it as it is.
    assert yaml.safe_load(yaml.safe_dump(data)) == data
    assert json.loads(json.dumps(data)) == data


def test_plain_data_keeps_an_absent_optional_value() -> None:
    config = from_dict(Outer, valid_data())

    assert to_data(config)["seed"] is None
    assert from_dict(Outer, to_data(config)) == config


def test_value_that_no_schema_supports_cannot_become_data() -> None:
    with pytest.raises(TypeError, match="cannot convert set to config data"):
        to_data({1, 2})


@pytest.mark.parametrize(
    ("file", "schema"),
    [
        ("robots/ur5e.yaml", RobotConfig),
        ("scenes/train.yaml", SceneConfig),
        ("scenes/ood.yaml", SceneConfig),
        ("scenes/ood_place.yaml", SceneConfig),
        ("scenes/train_middle.yaml", SceneConfig),
        ("collision/checker.yaml", CollisionConfig),
        ("planners/rrt_connect.yaml", RRTConnectPlannerConfig),
    ],
)
def test_shipped_configs_survive_the_way_to_a_stored_run_and_back(
    repo_root: Path, tmp_path: Path, file: str, schema: type
) -> None:
    config = load_config(repo_root / "configs" / file, schema)
    stored = tmp_path / "config.yaml"

    stored.write_text(yaml.safe_dump(to_data(config), sort_keys=False), encoding="utf-8")

    assert load_config(stored, schema) == config
