"""The learned path models: the network they share and the MSE baseline.

A model maps the encoding of a scene to a whole path in one forward pass. The
network predicts the K - 2 inner waypoints in normalized joint angles; the
first and the last waypoint are the start and the goal of the input
(``movefree.learning.paths_from_outputs``).

Every model exposes ``sample(x, n, seed)``, which returns ``m <= n`` candidate
paths for one scene. The MSE baseline is deterministic and returns one path,
whatever ``n`` is: a caller reads the number of candidates from the result.

Units: angles in radians.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from movefree.learning.data import Normalization, paths_from_outputs
from movefree.scenes import encoding_size

# The slope that PyTorch assumes when it initializes a linear layer: with it the weights
# are uniform within 1 / sqrt(fan in), the default of ``torch.nn.Linear``.
_INITIALIZATION_SLOPE = math.sqrt(5.0)
# A path with fewer waypoints has no inner waypoint for a network to predict.
_MIN_WAYPOINTS = 3


class PathNetwork(nn.Module):
    """A fully connected network from normalized inputs to normalized inner waypoints.

    Hidden layers are linear layers with ReLU; the last layer is linear. The
    weights are drawn from an explicit generator, as PyTorch draws them by
    default for a linear layer, and nothing is drawn from its global
    generator: a network is a function of its sizes and of the seed of that
    generator.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        waypoints: int,
        dof: int,
        generator: torch.Generator,
    ) -> None:
        """Builds the network and draws its weights.

        Args:
            input_size: Number of values of an input: the size of a scene
                encoding, plus what a model appends to it.
            hidden_sizes: Width of every hidden layer, at least one.
            waypoints: Number K of waypoints of a path; the network outputs
                the K - 2 inner ones.
            dof: Number of joints.
            generator: Generator that the initial weights are drawn from.

        Raises:
            ValueError: If a size is too small for a network or a path.
        """
        super().__init__()
        if input_size < 1 or dof < 1 or not hidden_sizes or min(hidden_sizes) < 1:
            raise ValueError(
                f"a network needs inputs, joints and hidden layers of at least one value, got "
                f"{input_size} inputs, {dof} joints and hidden layers of {list(hidden_sizes)}"
            )
        if waypoints < _MIN_WAYPOINTS:
            raise ValueError(
                f"a path needs at least {_MIN_WAYPOINTS} waypoints for an inner one, "
                f"got {waypoints}"
            )
        self.input_size = input_size
        self.hidden_sizes = tuple(hidden_sizes)
        self.waypoints = waypoints
        self.dof = dof
        sizes = [input_size, *self.hidden_sizes]
        layers: list[nn.Module] = []
        # A linear layer draws its weights from the global generator of PyTorch when it is
        # made; skip_init makes it without that draw, and the weights are drawn below.
        for size_in, size_out in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.utils.skip_init(nn.Linear, size_in, size_out), nn.ReLU()]
        layers.append(nn.utils.skip_init(nn.Linear, sizes[-1], (waypoints - 2) * dof))
        self.layers = nn.Sequential(*layers)
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                bound = 1.0 / math.sqrt(layer.in_features)
                nn.init.kaiming_uniform_(layer.weight, a=_INITIALIZATION_SLOPE, generator=generator)
                nn.init.uniform_(layer.bias, -bound, bound, generator=generator)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predicts inner waypoints.

        Args:
            inputs: Normalized inputs, shape ``(n, input_size)``.

        Returns:
            Normalized inner waypoints, shape ``(n, K - 2, dof)``.
        """
        return self.layers(inputs).reshape(len(inputs), self.waypoints - 2, self.dof)


class MseModel(nn.Module):
    """The MSE baseline: one deterministic path per scene.

    Trained on scenes whose paths pass the obstacle on different sides, it
    predicts their average, which can pass through the obstacle; that is the
    problem it is there to show.
    """

    kind = "mse"

    def __init__(self, network: PathNetwork, normalization: Normalization) -> None:
        """Wraps a network.

        Args:
            network: The network; its input is a normalized scene encoding.
            normalization: The normalization of the data the model is trained on.

        Raises:
            ValueError: If the network and the normalization are not for the
                same robot, or the input of the network is not a scene encoding.
        """
        super().__init__()
        if network.dof != normalization.dof or network.input_size != encoding_size(network.dof):
            raise ValueError(
                f"a network with inputs of {network.input_size} values for {network.dof} joints "
                f"does not fit a normalization for {normalization.dof} joints and scene "
                f"encodings of {encoding_size(normalization.dof)} values"
            )
        self.network = network
        self.normalization = normalization

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predicts the inner waypoints of the path of every scene.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.

        Returns:
            Normalized inner waypoints, shape ``(n, K - 2, dof)``.
        """
        return self.network(inputs)

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Mean squared error between the predicted and the expert waypoints.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.
            targets: Normalized inner waypoints of the expert paths, shape
                ``(n, K - 2, dof)``.

        Returns:
            The mean over all paths, waypoints and joints, in normalized units.
        """
        return nn.functional.mse_loss(self(inputs), targets)

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Returns the candidate paths of the model for one scene.

        Args:
            x: Raw scene encoding, shape ``(encoding size,)``; not normalized.
            n: Largest number of candidates that are wanted, at least 1.
            seed: Seed of the query. The baseline draws nothing, so its path
                does not depend on it; the argument is that of every model.

        Returns:
            Paths of shape ``(m, K, dof)`` [rad] with ``m <= n``. The baseline
            has one path per scene: ``m`` is 1. Every path starts at the start
            and ends at the goal of ``x``, bit for bit.

        Raises:
            ValueError: If ``n`` is below 1 or ``x`` is not one scene encoding.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.network.input_size,):
            raise ValueError(
                f"x must be one scene encoding of {self.network.input_size} values, "
                f"got an array of shape {x.shape}"
            )
        device = next(self.parameters()).device
        inputs = torch.as_tensor(
            self.normalization.normalize_inputs(x[None, :]), dtype=torch.float32
        ).to(device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            outputs = self(inputs).cpu().numpy()
        self.train(was_training)
        return paths_from_outputs(self.normalization, x[None, :], outputs)
