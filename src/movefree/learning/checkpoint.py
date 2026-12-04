"""The checkpoint of a trained model: one file format for every kind of model.

A checkpoint holds everything that is needed to build a model again without
its dataset, and to tell where it came from:

* ``format``: the version of this file format;
* ``model``: the kind of the model, ``mse`` or ``cvae``;
* ``network``: the sizes of its network, among them the number K of waypoints
  of a path and the number of joints; for the CVAE these are the sizes of its
  decoder, with the size of the scene encoding as the input size, and also the
  number of latent dimensions and the hidden sizes of its encoder;
* ``state``: the weights;
* ``normalization``: the normalization of the data the model was trained on,
  in float64; for a model that predicts offsets from the straight motion
  instead of joint angles, also the mean and the deviation of those offsets,
  which say that it is such a model; for a model that is shown no obstacle,
  also ``hide_obstacles``, true; for a model of the ``tool_frame`` encoding,
  also the statistics of its derived values and the minimum horizontal length
  of its frames, which say that it is such a model. Its derivation is built
  again from the robot config when the file is read;
* ``epoch``: the epoch after which the model was stored, the selected one;
* ``validation``: the rates of the validation pass of that epoch;
* ``training_config``: the whole training config of the run as plain data,
  among it the seed, the path selection, the share of the training scenes,
  the network size and the optimization;
* ``dataset_name`` and ``dataset_version``: the folder of the dataset and its
  content hash;
* ``git_commit`` and ``work_tree_modified``: the code of the run;
* ``torch_version``: the version of PyTorch that wrote the file.

The file is written with ``torch.save`` and holds tensors and plain values
only, so it is read with ``weights_only=True``, which runs no code of the file.
A checkpoint is never overwritten.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from movefree.config import RobotConfig
from movefree.learning.data import Normalization
from movefree.learning.features import FRAME_POSITION, TOOL_VALUES, ToolFrame
from movefree.learning.metrics import RATE_NAMES
from movefree.learning.models import (
    CvaeModel,
    MseModel,
    PathModel,
    PathNetwork,
    PosteriorNetwork,
)
from movefree.scenes import SLOT_GEOMETRY

CHECKPOINT_FORMAT = 2
"""Version of the checkpoint file; another version is refused.

Format 1 lacked the git commit, the PyTorch version, the name of the dataset
and the validation rates. The CVAE is a second kind of model in format 2: a
file of the MSE baseline is the same with and without it.
"""

_NORMALIZATION_FIELDS = ("joint_mean", "joint_std", "obstacle_mean", "obstacle_std")
# Only in the file of a model that predicts offsets from the straight motion.
_OFFSET_FIELDS = ("offset_mean", "offset_std")
# Only in the file of a model that is shown no obstacle, as a boolean tensor of one value.
_HIDE_OBSTACLES = "hide_obstacles"
# Only in the file of a model of the tool_frame encoding: the statistics of its derived
# values, and the minimum horizontal length of its frames as a float64 tensor of one value.
_TOOL_FRAME_FIELDS = ("tool_mean", "tool_std", "frame_mean", "frame_std")
_MIN_HORIZONTAL = "tool_frame_min_horizontal_distance"
# Number of values of the centre of an obstacle in a frame.
_FRAME_POSITION_VALUES = FRAME_POSITION.stop - FRAME_POSITION.start
_DEVIATION_SUFFIX = "_std"
# What a checkpoint says about where its model came from, with the type of every value.
_PROVENANCE_TYPES: dict[str, type] = {
    "epoch": int,
    "validation": dict,
    "training_config": dict,
    "dataset_name": str,
    "dataset_version": str,
    "git_commit": str,
    "work_tree_modified": bool,
    "torch_version": str,
}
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
        validation: The rates of the validation pass of that epoch.
        training_config: The training config of the run as plain data.
        dataset_name: Folder name of the dataset the model was trained on.
        dataset_version: Content hash of that dataset.
        git_commit: Commit of the code that trained the model.
        work_tree_modified: Whether the work tree differed from that commit.
        torch_version: Version of PyTorch that wrote the checkpoint.
    """

    model: PathModel
    epoch: int
    validation: Mapping[str, float]
    training_config: Mapping[str, Any]
    dataset_name: str
    dataset_version: str
    git_commit: str
    work_tree_modified: bool
    torch_version: str


def save_checkpoint(
    path: Path,
    model: PathModel,
    *,
    epoch: int,
    validation: Mapping[str, float],
    training_config: Mapping[str, Any],
    dataset_name: str,
    dataset_version: str,
    git_commit: str,
    work_tree_modified: bool,
) -> None:
    """Writes a model to a new file.

    The content is first written to memory and read back the way a checkpoint
    is read, so a file is made only of what can be loaded again.

    Args:
        path: The file; it must not exist.
        model: The model.
        epoch: Number of the epoch after which the model is stored.
        validation: The rates of the validation pass of that epoch.
        training_config: The training config of the run as plain data
            (``movefree.config.to_data``).
        dataset_name: Folder name of the dataset the model was trained on.
        dataset_version: Content hash of that dataset.
        git_commit: Commit of the code of the run.
        work_tree_modified: Whether the work tree differed from that commit.

    Raises:
        CheckpointError: If the file exists already, or the content holds a
            value that a checkpoint cannot store, such as a path or a NumPy
            number in the training config. No file is written then.
    """
    normalization = model.normalization
    if isinstance(model, CvaeModel):
        network = model.decoder
        sizes = {
            "input_size": model.encoder.scene_size,
            "latent_size": model.latent_size,
            "encoder_hidden_sizes": list(model.encoder.hidden_sizes),
        }
    else:
        network = model.network
        sizes = {"input_size": network.input_size}
    content = {
        "format": CHECKPOINT_FORMAT,
        "model": model.kind,
        "network": {
            **sizes,
            "hidden_sizes": list(network.hidden_sizes),
            "waypoints": network.waypoints,
            "dof": network.dof,
        },
        "state": {name: values.detach().cpu() for name, values in model.state_dict().items()},
        # Float64, as the normalization is computed: a path is built in float64.
        "normalization": {
            field: torch.from_numpy(getattr(normalization, field).copy())
            for field in (
                *_NORMALIZATION_FIELDS,
                *(_OFFSET_FIELDS if normalization.offset_mean is not None else ()),
                *(_TOOL_FRAME_FIELDS if normalization.tool_frame is not None else ()),
            )
        }
        | ({_HIDE_OBSTACLES: torch.tensor(True)} if normalization.hide_obstacles else {})
        | (
            {
                _MIN_HORIZONTAL: torch.tensor(
                    normalization.tool_frame.min_horizontal_distance, dtype=torch.float64
                )
            }
            if normalization.tool_frame is not None
            else {}
        ),
        "epoch": epoch,
        "validation": dict(validation),
        "training_config": dict(training_config),
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "work_tree_modified": work_tree_modified,
        # A plain string: torch.__version__ is an object that is not read back without pickle.
        "torch_version": str(torch.__version__),
    }
    buffer = io.BytesIO()
    try:
        torch.save(content, buffer)
        # The derivation of a tool_frame model is its own: it is what the file is read back with.
        _model_of(
            torch.load(io.BytesIO(buffer.getvalue()), weights_only=True),
            lambda _: normalization.tool_frame,
        )
    # What torch raises for a value that it cannot store or read back depends on the value.
    except Exception as err:  # noqa: BLE001
        raise CheckpointError(f"the content of a checkpoint cannot be stored: {err}") from err
    try:
        with Path(path).open("xb") as file:
            file.write(buffer.getvalue())
    except FileExistsError as err:
        raise CheckpointError(f"{path} exists already; a checkpoint is never overwritten") from err


def load_checkpoint(
    path: Path,
    device: torch.device,
    robot: RobotConfig | None = None,
    root: Path | None = None,
) -> Checkpoint:
    """Reads a model from a checkpoint.

    Args:
        path: The file.
        device: Device that the model is put on.
        robot: Robot config of the model; needed for a model of the
            ``tool_frame`` encoding, whose derivation is built from it.
        root: Directory that ``robot.mjcf_path`` is relative to; with ``robot``.

    Returns:
        The model, in evaluation mode, with the epoch, the dataset version and
        the training config it was stored with.

    Raises:
        CheckpointError: If the file cannot be read, is not a checkpoint of
            this format, holds a kind of model that is not known, or its
            content does not fit together; or if it holds a model of the
            ``tool_frame`` encoding and no robot config is given.
    """

    def tool_frame_of(min_horizontal_distance: float) -> ToolFrame:
        if robot is None or root is None:
            raise CheckpointError(
                "a model of the tool_frame encoding is read with the config of its robot"
            )
        try:
            return ToolFrame(robot, Path(root), min_horizontal_distance)
        # The derivation compiles the robot model; what that raises depends on the model.
        except Exception as err:  # noqa: BLE001
            raise CheckpointError(f"the tool frame of the model cannot be built: {err}") from err

    try:
        content = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError as err:
        raise CheckpointError(f"{path} does not exist") from err
    # What torch.load raises for a file that is not its own depends on the file.
    except Exception as err:  # noqa: BLE001
        raise CheckpointError(f"cannot read {path} as a checkpoint: {err}") from err
    try:
        model = _model_of(content, tool_frame_of)
    except CheckpointError as err:
        raise CheckpointError(f"{path}: {err}") from err
    # Outside the checks above: an error of the device is not an error of the file.
    return Checkpoint(
        model=model.to(device).eval(),
        **{field: content[field] for field in _PROVENANCE_TYPES},
    )


def _model_of(content: object, tool_frame_of: Callable[[float], ToolFrame | None]) -> PathModel:
    """Builds the model of the content of a checkpoint on the CPU, checking the content.

    Args:
        content: What the file holds.
        tool_frame_of: Builds the derivation of a model of the ``tool_frame``
            encoding from its minimum horizontal length; asked only for such a model.

    Raises:
        CheckpointError: If the content is not that of a checkpoint of this format.
    """
    if not isinstance(content, dict) or content.get("format") != CHECKPOINT_FORMAT:
        found = content.get("format") if isinstance(content, dict) else None
        raise CheckpointError(
            f"not a checkpoint of format {CHECKPOINT_FORMAT} (its format is {found!r})"
        )
    kind = content.get("model")
    if kind not in (MseModel.kind, CvaeModel.kind):
        raise CheckpointError(f"a model of the unknown kind {kind!r}")
    try:
        for field, expected in _PROVENANCE_TYPES.items():
            value = content[field]
            # A boolean is an integer for Python; an epoch is not a boolean.
            if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
                raise CheckpointError(
                    f"the value {field} must be of the type {expected.__name__}, got {value!r}"
                )
        if content["epoch"] < 1:
            raise CheckpointError(f"the epoch must be at least 1, got {content['epoch']}")
        rates = content["validation"]
        if sorted(rates) != sorted(RATE_NAMES) or not all(
            isinstance(rate, float) and 0.0 <= rate <= 1.0 for rate in rates.values()
        ):
            raise CheckpointError(
                f"the validation must hold the rates {', '.join(RATE_NAMES)} as numbers "
                f"from 0 to 1, got {rates!r}"
            )
        sizes = content["network"]
        latent_size = sizes["latent_size"] if kind == CvaeModel.kind else 0
        # The weights that are drawn here are replaced by the stored ones.
        generator = torch.Generator().manual_seed(0)
        network = PathNetwork(
            input_size=sizes["input_size"] + latent_size,
            hidden_sizes=tuple(sizes["hidden_sizes"]),
            waypoints=sizes["waypoints"],
            dof=sizes["dof"],
            generator=generator,
        )
        stored = dict(content["normalization"])
        missing = [field for field in _NORMALIZATION_FIELDS if field not in stored]
        unknown = sorted(
            set(stored)
            - set(_NORMALIZATION_FIELDS)
            - set(_OFFSET_FIELDS)
            - set(_TOOL_FRAME_FIELDS)
            - {_HIDE_OBSTACLES, _MIN_HORIZONTAL}
        )
        if missing:
            raise CheckpointError(f"the normalization lacks the value(s) {missing}")
        if unknown:
            raise CheckpointError(f"the normalization holds the unknown value(s) {unknown}")
        hide_obstacles = _HIDE_OBSTACLES in stored
        if hide_obstacles:
            flag = stored.pop(_HIDE_OBSTACLES)
            # Written only when it is true; anything else is not what this format writes.
            if not (
                isinstance(flag, torch.Tensor)
                and flag.dtype == torch.bool
                and flag.shape == ()
                and bool(flag)
            ):
                raise CheckpointError(
                    f"the normalization value {_HIDE_OBSTACLES} must be a true boolean, "
                    f"got {flag!r}"
                )
        tool_frame = None
        if _MIN_HORIZONTAL in stored:
            distance = stored.pop(_MIN_HORIZONTAL)
            if not (
                isinstance(distance, torch.Tensor)
                and distance.dtype == torch.float64
                and distance.shape == ()
                and bool(torch.isfinite(distance))
                and float(distance) > 0.0
            ):
                raise CheckpointError(
                    f"the normalization value {_MIN_HORIZONTAL} must be a positive length, "
                    f"got {distance!r}"
                )
            missing_frame = [field for field in _TOOL_FRAME_FIELDS if field not in stored]
            if missing_frame:
                raise CheckpointError(f"the normalization lacks the value(s) {missing_frame}")
            tool_frame = tool_frame_of(float(distance))
            if tool_frame is None or tool_frame.min_horizontal_distance != float(distance):
                raise CheckpointError(
                    "the tool frame of the model is not the one it was stored with"
                )
        elif any(field in stored for field in _TOOL_FRAME_FIELDS):
            raise CheckpointError(
                f"the normalization holds statistics of derived values without {_MIN_HORIZONTAL}"
            )
        statistics = {field: values.numpy() for field, values in stored.items()}
        shapes = {
            "joint_mean": (network.dof,),
            "joint_std": (network.dof,),
            "obstacle_mean": (_OBSTACLE_VALUES,),
            "obstacle_std": (_OBSTACLE_VALUES,),
            **dict.fromkeys(_OFFSET_FIELDS, (network.dof,)),
            "tool_mean": (TOOL_VALUES,),
            "tool_std": (TOOL_VALUES,),
            "frame_mean": (_FRAME_POSITION_VALUES,),
            "frame_std": (_FRAME_POSITION_VALUES,),
        }
        for field, values in statistics.items():
            if values.shape != shapes[field] or not np.all(np.isfinite(values)):
                raise CheckpointError(
                    f"the normalization value {field} must be finite with the shape "
                    f"{shapes[field]}, got the shape {values.shape}"
                )
            # A value is divided by its deviation.
            if field.endswith(_DEVIATION_SUFFIX) and not np.all(values > 0.0):
                raise CheckpointError(f"the normalization value {field} must be positive")
        normalization = Normalization(
            **statistics, hide_obstacles=hide_obstacles, tool_frame=tool_frame
        )
        model: PathModel
        if kind == CvaeModel.kind:
            encoder = PosteriorNetwork(
                scene_size=sizes["input_size"],
                hidden_sizes=tuple(sizes["encoder_hidden_sizes"]),
                waypoints=sizes["waypoints"],
                dof=sizes["dof"],
                latent_size=latent_size,
                generator=generator,
            )
            model = CvaeModel(encoder, network, normalization)
        else:
            model = MseModel(network, normalization)
        model.load_state_dict(content["state"])
        if not all(torch.isfinite(values).all() for values in model.state_dict().values()):
            raise CheckpointError("the weights of the model are not all finite")
    except (KeyError, TypeError, AttributeError, RuntimeError, ValueError) as err:
        if isinstance(err, CheckpointError):
            raise
        raise CheckpointError(f"the content is not what a checkpoint holds: {err}") from err
    return model
