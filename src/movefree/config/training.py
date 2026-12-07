"""Configuration schema of a training run (``configs/training/*.yaml``).

Each model has its own file, which holds the size of its network. Both models
are trained by the same loop, so they share this schema: the data of a run,
its seed and device, the network and the optimization. The file of the CVAE
has one section more, ``cvae``: its latent variable, its encoder and the
weight of the KL divergence in its loss.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Selection = Literal["all", "one_per_class", "shortest_per_class"]
Target = Literal["absolute", "offsets"]
Encoding = Literal["base", "tool_frame"]
Device = Literal["cpu", "mps", "cuda"]
Model = Literal["mse", "cvae"]
SelectionStart = Literal["first_pass", "after_warmup"]

NAME = re.compile(r"[A-Za-z0-9]+([_-][A-Za-z0-9]+)*")
"""A name of a dataset folder or of a split: letters, digits, underscores and hyphens."""
# A path with fewer waypoints has no inner waypoint for a model to predict.
_MIN_WAYPOINTS = 3


@dataclass(frozen=True)
class TrainingDataConfig:
    """The paths that a run trains on and validates with.

    Attributes:
        dataset: Name of the folder of the dataset in the data directory, for
            example ``2026-12-01_1514_development``.
        train_split: Name of the split that the model is fitted to.
        validation_split: Name of the split that the model is validated on.
        waypoints: Number K of waypoints of a path. A model predicts the
            K - 2 inner ones; the first and the last are the start and the
            goal of its input.
        selection: Which paths of a scene are used. ``all``, the default of
            both models since phase 3, step 6: every path. ``one_per_class``:
            one path per homotopy class, the one with the lowest planner
            seed. ``shortest_per_class``: one path per homotopy class, the
            shortest in joint space, on a tie the one with the lowest planner
            seed.
        planner_seeds: Of how many planner seeds of a scene the paths are
            used, in training and in validation alike: ``None``, the default,
            every stored planner seed; a number k, the planner seeds 0 to
            k - 1, whichever of them were solved. The selection then chooses
            among these paths. The classes that the expert found in a scene,
            against which the class coverage is measured, come from every
            stored path, whatever k.
        train_scene_fraction: Share of the scenes of the training split that
            are used, in (0, 1]: the scenes with the lowest seeds, their
            number rounded to the nearest whole scene, a half up, counted among
            the scenes that have a path of the first ``planner_seeds``. Every
            scene keeps all of its selected paths. The validation split is
            always used whole.
        target: What a model predicts for an inner waypoint. ``absolute``,
            the default: its joint angles. ``offsets``: its offset from the
            straight joint-space motion from the start to the goal, at the
            same fraction of the way; a prediction of zero is then the
            straight motion. For one comparison.
        hide_obstacles: Whether the model is shown every obstacle slot
            empty, its flag zero, in training, in the selection and in every
            evaluation, while its paths are judged against the true
            obstacles: a control of whether the obstacle input adds anything.
            ``False``, the default: the model sees the obstacles.
        encoding: What a model is given of a scene. ``base``, the default:
            the scene encoding (``movefree.scenes.encode_scene``).
            ``tool_frame``: the scene encoding with derived values appended
            (``movefree.learning.features``): the tool position at the
            start, at the goal and at the middle of the straight joint-space
            motion, and every obstacle in a frame at that middle tool position.
        tool_frame_min_horizontal_distance: For ``tool_frame``: the shortest
            horizontal length [m] of a direction that the frame takes its
            first axis from; a shorter one falls back to the next direction.
    """

    dataset: str
    train_split: str
    validation_split: str
    waypoints: int
    selection: Selection
    train_scene_fraction: float
    target: Target = "absolute"
    hide_obstacles: bool = False
    encoding: Encoding = "base"
    tool_frame_min_horizontal_distance: float = 0.01
    planner_seeds: int | None = None

    def __post_init__(self) -> None:
        for field, value in (
            ("dataset", self.dataset),
            ("train_split", self.train_split),
            ("validation_split", self.validation_split),
        ):
            if not NAME.fullmatch(value):
                raise ValueError(
                    f"{field} must be a name of letters, digits, underscores and hyphens, "
                    f"got {value!r}"
                )
        if self.train_split == self.validation_split:
            raise ValueError(
                f"train_split and validation_split must differ, both are {self.train_split!r}"
            )
        if self.waypoints < _MIN_WAYPOINTS:
            raise ValueError(f"waypoints must be at least {_MIN_WAYPOINTS}, got {self.waypoints}")
        if not (
            math.isfinite(self.train_scene_fraction) and 0.0 < self.train_scene_fraction <= 1.0
        ):
            raise ValueError(
                f"train_scene_fraction must lie in (0, 1], got {self.train_scene_fraction}"
            )
        if self.planner_seeds is not None and self.planner_seeds < 1:
            raise ValueError(f"planner_seeds must be at least 1, got {self.planner_seeds}")
        if not (
            math.isfinite(self.tool_frame_min_horizontal_distance)
            and self.tool_frame_min_horizontal_distance > 0.0
        ):
            raise ValueError(
                f"tool_frame_min_horizontal_distance must be a positive length, "
                f"got {self.tool_frame_min_horizontal_distance}"
            )


@dataclass(frozen=True)
class NetworkConfig:
    """Size of the network of a model.

    Attributes:
        hidden_sizes: Width of every hidden layer, in their order; at least
            one layer.
    """

    hidden_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.hidden_sizes or min(self.hidden_sizes) < 1:
            raise ValueError(
                f"hidden_sizes must list at least one layer of at least one unit, "
                f"got {list(self.hidden_sizes)}"
            )


@dataclass(frozen=True)
class OptimizationConfig:
    """How a model is fitted: Adam on minibatches.

    Attributes:
        learning_rate: Learning rate of Adam.
        batch_size: Number of paths per step; the last batch of an epoch may
            be smaller.
        epochs: Number of passes over the training paths.
    """

    learning_rate: float
    batch_size: int
    epochs: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0.0):
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")


@dataclass(frozen=True)
class ValidationConfig:
    """How a model is validated on its paths while it is trained.

    Attributes:
        samples: Number N of candidate paths that a model is asked for in
            every validation scene. The any-of-N success rate, by which a
            model is selected, is the share of scenes with at least one
            successful path among them.
        every_epochs: A validation pass runs after every this many epochs,
            and after the last epoch. The model is selected among the epochs
            with a pass.
        scenes: Number of validation scenes that the passes of a training
            run on: those with the lowest seeds. The model is selected on
            them, and the other scenes of the validation split are held out:
            the analysis of the selected model reports on them, so that its
            rates are not the best of many passes on the same scenes. It
            must leave at least one scene out. ``None``, the default: every
            pass runs on all validation scenes, and nothing is held out.
        selection_start: From which pass on a model can be selected.
            ``first_pass``, the default: from the first one; the runs before
            this option was added were selected so, and their stored configs
            do not name it. ``after_warmup``: for the CVAE, only from the
            first pass at an epoch at which the weight of the KL term has
            reached ``beta``, the end of its warm-up
            (``CvaeConfig.beta_warmup_epochs``); every pass still runs and is
            recorded. For a model without a warm-up both are the same.
    """

    samples: int
    every_epochs: int
    scenes: int | None = None
    selection_start: SelectionStart = "first_pass"

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise ValueError(f"samples must be at least 1, got {self.samples}")
        if self.every_epochs < 1:
            raise ValueError(f"every_epochs must be at least 1, got {self.every_epochs}")
        if self.scenes is not None and self.scenes < 1:
            raise ValueError(f"scenes must be at least 1 or null, got {self.scenes}")


@dataclass(frozen=True)
class CvaeConfig:
    """What the CVAE has besides its decoder, which is the network of ``NetworkConfig``.

    The loss of the CVAE on a path is the mean squared error of the decoded
    waypoints plus ``weight * KL / D``: KL is the Kullback-Leibler divergence
    from the posterior of z, which the encoder gives for the path, to the
    standard normal prior, summed over the latent dimensions [nats], and D is
    the number of values that the decoder predicts for a path, (K - 2) times
    the number of joints. Dividing by D keeps the loss a mean per value, as
    the loss of the baseline is. With ``weight = 2 * variance`` this is the
    negative evidence lower bound of a decoder with normal noise of that
    variance, in normalized units, up to a factor and a constant.

    Attributes:
        latent_size: Number of dimensions of the latent variable z, at least 1.
        encoder_hidden_sizes: Width of every hidden layer of the encoder, in
            their order; at least one layer.
        beta: The weight of the KL term after the warm-up, not negative.
        beta_warmup_epochs: Number of epochs over which the weight rises to
            ``beta``: in epoch e it is ``beta * e / beta_warmup_epochs``,
            from the first epoch on, and ``beta`` after that. 0 for no
            warm-up: ``beta`` in every epoch.
    """

    latent_size: int
    encoder_hidden_sizes: tuple[int, ...]
    beta: float
    beta_warmup_epochs: int

    def __post_init__(self) -> None:
        if self.latent_size < 1:
            raise ValueError(f"latent_size must be at least 1, got {self.latent_size}")
        if not self.encoder_hidden_sizes or min(self.encoder_hidden_sizes) < 1:
            raise ValueError(
                f"encoder_hidden_sizes must list at least one layer of at least one unit, "
                f"got {list(self.encoder_hidden_sizes)}"
            )
        if not (math.isfinite(self.beta) and self.beta >= 0.0):
            raise ValueError(f"beta must be finite and not negative, got {self.beta}")
        if self.beta_warmup_epochs < 0:
            raise ValueError(
                f"beta_warmup_epochs must not be negative, got {self.beta_warmup_epochs}"
            )


@dataclass(frozen=True)
class TrainingConfig:
    """What a training run is made from.

    Attributes:
        model: Kind of the model: ``mse``, the regression baseline, or
            ``cvae``, the conditional variational autoencoder.
        robot: Robot config, as a path relative to ``configs/``.
        collision: Collision checker config of the evaluation, relative to
            ``configs/``. Every target is checked with it when the data of a
            run is loaded.
        data: The paths of the run.
        seed: Seed of the run, not negative. Every source of randomness of a
            run draws from a stream of its own that is derived from this seed
            and from the name of the stream (``movefree.learning.stream_seed``).
        device: Device that the tensors and the model are on. ``cpu`` gives
            the same numbers on every run of a machine; ``mps`` is the GPU of
            an Apple Silicon Mac and ``cuda`` an NVIDIA GPU. A run fails on a
            machine that does not have its device.
        network: Size of the network of the model; for the CVAE, of its
            decoder, which is the network of the baseline with z appended to
            its input.
        optimization: Learning rate, batch size and number of epochs.
        validation: The validation passes on the paths of the model.
        cvae: The latent variable, the encoder and the KL weight of the CVAE;
            present exactly when ``model`` is ``cvae``.
    """

    model: Model
    robot: Path
    collision: Path
    data: TrainingDataConfig
    seed: int
    device: Device
    network: NetworkConfig
    optimization: OptimizationConfig
    validation: ValidationConfig
    cvae: CvaeConfig | None = None

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {self.seed}")
        if (self.model == "cvae") != (self.cvae is not None):
            raise ValueError(
                f"the section cvae belongs to the model cvae and to no other: the model is "
                f"{self.model!r} and the section is {'present' if self.cvae else 'missing'}"
            )
        # Decided by the owner (docs/DECISIONS.md, 2026-12-05): a warm-up shorter than the
        # training, so that the training goes on after it and the model is not just the
        # one of the last epoch, which always has a pass.
        if (
            self.validation.selection_start == "after_warmup"
            and self.cvae is not None
            and self.cvae.beta_warmup_epochs >= self.optimization.epochs
        ):
            raise ValueError(
                f"selection_start after_warmup needs a warm-up shorter than the training: "
                f"beta_warmup_epochs is {self.cvae.beta_warmup_epochs} of "
                f"{self.optimization.epochs} epochs"
            )
