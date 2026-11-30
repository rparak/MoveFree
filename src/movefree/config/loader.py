"""Strict loading of YAML files into typed, frozen dataclasses.

A configuration schema is a (possibly nested) dataclass. The loader checks every
value against the type annotation of its field and rejects unknown keys, missing
keys, wrong types and non-finite numbers. Range checks belong to the schema: a
dataclass validates its own values in ``__post_init__`` by raising ``ValueError``,
which the loader reports together with the location of the offending entry.

Supported field annotations: ``bool``, ``int``, ``float``, ``str``,
``pathlib.Path``, ``typing.Literal``, nested dataclasses, ``tuple[T, ...]``,
fixed-length ``tuple[T1, T2]`` and unions such as ``T | None``.
"""

from __future__ import annotations

import dataclasses
import math
import re
import types
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T")

_ROOT = "<root>"

_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"
_MERGE_TAG = "tag:yaml.org,2002:merge"
# Decimal numbers only, as in the YAML 1.2 core schema. PyYAML follows YAML 1.1,
# which reads 1e-3 as a string and 010, 1:30 or 0b11 as octal, sexagesimal or
# binary numbers.
_INT_PATTERN = re.compile(r"^[-+]?(0|[1-9][0-9]*)$")
_FLOAT_PATTERN = re.compile(
    r"^[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?$"
    r"|^[-+]?\.(inf|Inf|INF)$"
    r"|^\.(nan|NaN|NAN)$"
)
_NUMBER_FIRST_CHARACTERS = list("-+0123456789.")


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or holds invalid values."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys.

    Plain PyYAML silently keeps the last of two equal keys, which would let a
    typo override a parameter without any error. Merge keys (``<<``) are
    rejected for the same reason: they override keys implicitly.

    Numbers are resolved by the decimal patterns above instead of the YAML 1.1
    rules of PyYAML.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Builds a mapping after checking that every key appears once."""
        if not isinstance(node, yaml.MappingNode):
            return super().construct_mapping(node, deep=deep)  # Reports the wrong node type.
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            line = key_node.start_mark.line + 1
            if key_node.tag == _MERGE_TAG:
                raise ConfigError(f"merge keys (<<) are not supported (line {line})")
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                continue  # The parent class reports unhashable keys.
            if key in seen:
                raise ConfigError(f"duplicate key {key!r} (line {line})")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


_UniqueKeyLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag not in (_INT_TAG, _FLOAT_TAG)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
# The int resolver is registered first: the float pattern also matches integers.
_UniqueKeyLoader.add_implicit_resolver(_INT_TAG, _INT_PATTERN, _NUMBER_FIRST_CHARACTERS)
_UniqueKeyLoader.add_implicit_resolver(_FLOAT_TAG, _FLOAT_PATTERN, _NUMBER_FIRST_CHARACTERS)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Reads a YAML file whose top level is a mapping.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed mapping, with plain Python values.

    Raises:
        ConfigError: If the file is missing or not UTF-8, is not valid YAML,
            has duplicate or merge keys, or its top level is not a mapping.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:
        raise ConfigError(f"{path}: cannot read file: {err}") from err
    try:
        # _UniqueKeyLoader derives from SafeLoader, so no arbitrary objects are built.
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except ConfigError as err:
        raise ConfigError(f"{path}: {err}") from err
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: invalid YAML: {err}") from err
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {_type_name(data)}")
    return data


def from_dict(cls: type[T], data: Mapping[str, Any], *, source: str = "config") -> T:
    """Builds a dataclass instance from a mapping, validating every value.

    Args:
        cls: Dataclass type that defines the schema.
        data: Mapping of field names to raw values, e.g. parsed YAML.
        source: Name of the data origin, used as the prefix of error messages.

    Returns:
        An instance of ``cls`` with all nested values converted.

    Raises:
        ConfigError: If ``data`` has unknown or missing keys, a value of the
            wrong type, or a value rejected by a schema's ``__post_init__``.
        TypeError: If ``cls`` is not a dataclass type or uses an annotation
            the loader does not support (an error in the schema, not the data).
    """
    if not (dataclasses.is_dataclass(cls) and isinstance(cls, type)):
        raise TypeError(f"{cls!r} is not a dataclass type")
    return _build_dataclass(cls, data, source, _ROOT)


def load_config(path: str | Path, cls: type[T]) -> T:
    """Loads a YAML file into a dataclass, validating every value.

    Args:
        path: Path to the YAML file.
        cls: Dataclass type that defines the schema.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: If the file cannot be read or does not match the schema.
    """
    return from_dict(cls, load_yaml(path), source=str(path))


def to_data(config: object) -> Any:  # noqa: ANN401
    """Converts a config back to plain data that YAML and JSON can store.

    The inverse of ``from_dict``: ``from_dict(type(config), to_data(config))``
    equals ``config``.

    Args:
        config: A config dataclass instance, or a value of one of its fields.

    Returns:
        Nested dictionaries, lists and scalars; paths become strings with
        forward slashes.

    Raises:
        TypeError: If a value has a type that no config schema supports.
    """
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return {
            field.name: to_data(getattr(config, field.name))
            for field in dataclasses.fields(config)
            if field.init
        }
    if isinstance(config, tuple):
        return [to_data(item) for item in config]
    if isinstance(config, Path):
        return config.as_posix()
    if config is None or isinstance(config, bool | int | float | str):
        return config
    raise TypeError(f"cannot convert {type(config).__name__} to config data")


def _build_dataclass(cls: type[T], data: object, source: str, where: str) -> T:
    """Converts a mapping into an instance of the dataclass ``cls``."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source}: {where}: expected a mapping, got {_type_name(data)}")

    fields = {field.name: field for field in dataclasses.fields(cls) if field.init}
    unknown = sorted(str(key) for key in data if key not in fields)
    if unknown:
        raise ConfigError(
            f"{source}: {where}: unknown key(s) {', '.join(unknown)}; allowed: {', '.join(fields)}"
        )
    missing = [
        name
        for name, field in fields.items()
        if name not in data
        and field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    ]
    if missing:
        raise ConfigError(f"{source}: {where}: missing key(s) {', '.join(missing)}")

    hints = get_type_hints(cls)
    kwargs = {
        name: _convert(value, hints[name], source, _join(where, name))
        for name, value in data.items()
    }
    try:
        return cls(**kwargs)
    except ValueError as err:
        raise ConfigError(f"{source}: {where}: {err}") from err


def _convert(value: object, annotation: Any, source: str, where: str) -> Any:  # noqa: ANN401
    """Converts a raw YAML value to the type named by ``annotation``."""
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        return _build_dataclass(annotation, value, source, where)

    origin = get_origin(annotation)
    if origin is tuple:
        return _convert_tuple(value, get_args(annotation), source, where)
    if origin is Literal:
        return _convert_literal(value, get_args(annotation), source, where)
    if origin in (Union, types.UnionType):
        return _convert_union(value, annotation, source, where)
    if annotation in _SCALAR_CONVERTERS:
        return _SCALAR_CONVERTERS[annotation](value, source, where)
    raise TypeError(f"{source}: {where}: unsupported annotation {annotation!r} in config schema")


def _convert_tuple(value: object, args: tuple[Any, ...], source: str, where: str) -> tuple:
    """Converts a YAML sequence to a homogeneous or fixed-length tuple."""
    if not isinstance(value, list):
        raise ConfigError(f"{source}: {where}: expected a sequence, got {_type_name(value)}")
    if len(args) == 2 and args[1] is Ellipsis:  # noqa: PLR2004 - the form tuple[T, ...]
        return tuple(
            _convert(item, args[0], source, f"{where}[{index}]") for index, item in enumerate(value)
        )
    if len(value) != len(args):
        raise ConfigError(
            f"{source}: {where}: expected a sequence of {len(args)} item(s), got {len(value)}"
        )
    return tuple(
        _convert(item, arg, source, f"{where}[{index}]")
        for index, (item, arg) in enumerate(zip(value, args, strict=True))
    )


def _convert_literal(value: object, choices: tuple[Any, ...], source: str, where: str) -> object:
    """Checks that a value is one of the allowed literals, with the same type."""
    for choice in choices:
        if type(value) is type(choice) and value == choice:
            return value
    allowed = ", ".join(repr(choice) for choice in choices)
    raise ConfigError(f"{source}: {where}: expected one of {allowed}, got {value!r}")


def _convert_union(value: object, annotation: Any, source: str, where: str) -> Any:  # noqa: ANN401
    """Converts a value to the first member of a union that accepts it."""
    members = get_args(annotation)
    if value is None:
        if type(None) in members:
            return None
        raise ConfigError(f"{source}: {where}: must not be null")
    errors: list[str] = []
    for member in members:
        if member is type(None):
            continue
        try:
            return _convert(value, member, source, where)
        except ConfigError as err:
            errors.append(str(err))
    if len(errors) == 1:
        raise ConfigError(errors[0])
    prefix = f"{source}: {where}: "
    reasons = "; ".join(error.removeprefix(prefix) for error in errors)
    raise ConfigError(f"{prefix}no type of the union accepts {value!r} ({reasons})")


def _convert_bool(value: object, source: str, where: str) -> bool:
    """Accepts only YAML booleans."""
    if not isinstance(value, bool):
        raise ConfigError(f"{source}: {where}: expected bool, got {_type_name(value)}")
    return value


def _convert_int(value: object, source: str, where: str) -> int:
    """Accepts only YAML integers; ``bool`` is not an integer here."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{source}: {where}: expected int, got {_type_name(value)}")
    return value


def _convert_float(value: object, source: str, where: str) -> float:
    """Accepts finite YAML numbers and returns them as ``float``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{source}: {where}: expected float, got {_type_name(value)}")
    try:
        number = float(value)
    except OverflowError as err:
        raise ConfigError(f"{source}: {where}: number is too large for a float") from err
    if not math.isfinite(number):
        raise ConfigError(f"{source}: {where}: expected a finite number, got {number}")
    return number


def _convert_str(value: object, source: str, where: str) -> str:
    """Accepts only YAML strings; numbers are not converted implicitly."""
    if not isinstance(value, str):
        raise ConfigError(f"{source}: {where}: expected str, got {_type_name(value)}")
    return value


def _convert_path(value: object, source: str, where: str) -> Path:
    """Accepts a non-empty YAML string and returns it as a path."""
    text = _convert_str(value, source, where)
    if not text:
        raise ConfigError(f"{source}: {where}: path must not be empty")
    return Path(text)


_SCALAR_CONVERTERS = {
    bool: _convert_bool,
    int: _convert_int,
    float: _convert_float,
    str: _convert_str,
    Path: _convert_path,
}


def _join(where: str, name: str) -> str:
    """Appends a field name to a location such as ``joints[2]``."""
    return name if where == _ROOT else f"{where}.{name}"


def _type_name(value: object) -> str:
    """Names the type of a raw value for error messages."""
    return "null" if value is None else type(value).__name__
