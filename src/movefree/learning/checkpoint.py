"""The checkpoint of a trained model: one file format for every kind of model.

A checkpoint holds the kind of the model, the sizes of its network, its
weights, the normalization of the data it was trained on, and where it came
from: the version of the dataset, the training config and the epoch. With it a
model can be built again without the dataset.

The file is written with ``torch.save`` and holds tensors and plain values
only, so it is read with ``weights_only=True``, which runs no code of the file.
A checkpoint is never overwritten.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from movefree.learning.data import Normalization
from movefree.learning.models import MseModel, PathNetwork
from movefree.scenes import SLOT_GEOMETRY

CHECKPOINT_FORMAT = 1
"""Version of the checkpoint file; another version is refused."""

_NORMALIZATION_FIELDS = ("joint_mean", "joint_std", "obstacle_mean", "obstacle_std")
# Number of lengths of an obstacle that are normalized: its position and its size.
_OBSTACLE_VALUES = SLOT_GEOMETRY.stop - SLOT_GEOMETRY.start


class CheckpointError(ValueError):
    """Raised when a checkpoint cannot be written, or a file is not a checkpoint of this format."""


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """A model as it was stored, and where it came from.

    Attributes:
        model: The model, in evaluation mode.
        epoch: Number of the epoch after which the model was stored.
        dataset_version: Content hash of the dataset the model was trained on.
        training_config: The training config of the run as plain data.
    """

    model: MseModel
    epoch: int
    dataset_version: str
    training_config: Mapping[str, Any]


def save_checkpoint(
    path: Path,
    model: MseModel,
    *,
    epoch: int,
    dataset_version: str,
    training_config: Mapping[str, Any],
) -> None:
    """Writes a model to a new file.

    The content is first written to memory and read back the way a checkpoint
    is read, so a file is made only of what can be loaded again.

    Args:
        path: The file; it must not exist.
        model: The model.
        epoch: Number of the epoch after which the model is stored.
        dataset_version: Content hash of the dataset the model was trained on.
        training_config: The training config of the run as plain data
            (``movefree.config.to_data``).

    Raises:
        CheckpointError: If the file exists already, or the content holds a
            value that a checkpoint cannot store, such as a path or a NumPy
            number in the training config. No file is written then.
    """
    network = model.network
    normalization = model.normalization
    content = {
        "format": CHECKPOINT_FORMAT,
        "model": model.kind,
        "network": {
            "input_size": network.input_size,
            "hidden_sizes": list(network.hidden_sizes),
            "waypoints": network.waypoints,
            "dof": network.dof,
        },
        "state": {name: values.detach().cpu() for name, values in model.state_dict().items()},
        # Float64, as the normalization is computed: a path is built in float64.
        "normalization": {
            field: torch.from_numpy(getattr(normalization, field).copy())
            for field in _NORMALIZATION_FIELDS
        },
        "epoch": epoch,
        "dataset_version": dataset_version,
        "training_config": dict(training_config),
    }
    buffer = io.BytesIO()
    try:
        torch.save(content, buffer)
        _model_of(torch.load(io.BytesIO(buffer.getvalue()), weights_only=True))
    # What torch raises for a value that it cannot store or read back depends on the value.
    except Exception as err:  # noqa: BLE001
        raise CheckpointError(f"the content of a checkpoint cannot be stored: {err}") from err
    try:
        with Path(path).open("xb") as file:
            file.write(buffer.getvalue())
    except FileExistsError as err:
        raise CheckpointError(f"{path} exists already; a checkpoint is never overwritten") from err


def load_checkpoint(path: Path, device: torch.device) -> Checkpoint:
    """Reads a model from a checkpoint.

    Args:
        path: The file.
        device: Device that the model is put on.

    Returns:
        The model, in evaluation mode, with the epoch, the dataset version and
        the training config it was stored with.

    Raises:
        CheckpointError: If the file cannot be read, is not a checkpoint of
            this format, holds a kind of model that is not known, or its
            content does not fit together.
    """
    try:
        content = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError as err:
        raise CheckpointError(f"{path} does not exist") from err
    # What torch.load raises for a file that is not its own depends on the file.
    except Exception as err:  # noqa: BLE001
        raise CheckpointError(f"cannot read {path} as a checkpoint: {err}") from err
    try:
        model = _model_of(content)
    except CheckpointError as err:
        raise CheckpointError(f"{path}: {err}") from err
    # Outside the checks above: an error of the device is not an error of the file.
    return Checkpoint(
        model=model.to(device).eval(),
        epoch=content["epoch"],
        dataset_version=content["dataset_version"],
        training_config=content["training_config"],
    )


def _model_of(content: object) -> MseModel:
    """Builds the model of the content of a checkpoint on the CPU, checking the content.

    Raises:
        CheckpointError: If the content is not that of a checkpoint of this format.
    """
    if not isinstance(content, dict) or content.get("format") != CHECKPOINT_FORMAT:
        found = content.get("format") if isinstance(content, dict) else None
        raise CheckpointError(
            f"not a checkpoint of format {CHECKPOINT_FORMAT} (its format is {found!r})"
        )
    if content.get("model") != MseModel.kind:
        raise CheckpointError(f"a model of the unknown kind {content.get('model')!r}")
    try:
        epoch, version = content["epoch"], content["dataset_version"]
        if isinstance(epoch, bool) or not isinstance(epoch, int) or not isinstance(version, str):
            raise CheckpointError(
                f"the epoch must be an integer and the dataset version a string, "
                f"got {epoch!r} and {version!r}"
            )
        if not isinstance(content["training_config"], dict):
            raise CheckpointError("the training config must be a mapping")
        sizes = content["network"]
        # The weights that are drawn here are replaced by the stored ones.
        network = PathNetwork(
            input_size=sizes["input_size"],
            hidden_sizes=tuple(sizes["hidden_sizes"]),
            waypoints=sizes["waypoints"],
            dof=sizes["dof"],
            generator=torch.Generator().manual_seed(0),
        )
        statistics = {
            field: content["normalization"][field].numpy() for field in _NORMALIZATION_FIELDS
        }
        shapes = {
            "joint_mean": (network.dof,),
            "joint_std": (network.dof,),
            "obstacle_mean": (_OBSTACLE_VALUES,),
            "obstacle_std": (_OBSTACLE_VALUES,),
        }
        for field, values in statistics.items():
            if values.shape != shapes[field] or not np.all(np.isfinite(values)):
                raise CheckpointError(
                    f"the normalization value {field} must be finite with the shape "
                    f"{shapes[field]}, got the shape {values.shape}"
                )
        model = MseModel(network, Normalization(**statistics))
        model.load_state_dict(content["state"])
        if not all(torch.isfinite(values).all() for values in model.state_dict().values()):
            raise CheckpointError("the weights of the model are not all finite")
    except (KeyError, TypeError, AttributeError, RuntimeError, ValueError) as err:
        if isinstance(err, CheckpointError):
            raise
        raise CheckpointError(f"the content is not what a checkpoint holds: {err}") from err
    return model
