"""The learned path models: the network they share, the MSE baseline and the CVAE.

A model maps the encoding of a scene to a whole path in one forward pass. The
network predicts the K - 2 inner waypoints, normalized: as joint angles or,
if the training config asks for it, as offsets from the straight motion from
start to goal (``Normalization.normalize_targets``). "Normalized inner
waypoints" below means either. The first and the last waypoint are the start
and the goal of the input (``movefree.learning.paths_from_outputs``).

Every model exposes ``sample(x, n, seed)``, which returns ``m <= n`` candidate
paths for one scene. The MSE baseline is deterministic and returns one path,
whatever ``n`` is: a caller reads the number of candidates from the result.
The CVAE returns ``n`` paths, one for each of ``n`` draws of its latent
variable z from the standard normal prior; its decoder is the network of the
baseline with z appended to its input.

Both are trained through ``loss_terms(inputs, targets, noise, kl_weight)``.
The noise of the latent variable is given by the caller, so a model draws
nothing by itself and its loss is a function of its arguments.

Units: angles in radians.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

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


class LossTerms(NamedTuple):
    """The loss of a model on some paths and what it is made of, in normalized units.

    Attributes:
        total: What the training minimizes.
        reconstruction: Mean squared error between the predicted and the
            expert waypoints, over all paths, waypoints and joints.
        kl: Kullback-Leibler divergence from the posterior of the latent
            variable to its prior, summed over the latent dimensions and
            averaged over the paths [nats]; zero for a model without a latent
            variable.
    """

    total: torch.Tensor
    reconstruction: torch.Tensor
    kl: torch.Tensor


def _linear_layers(sizes: Sequence[int], generator: torch.Generator) -> nn.Sequential:
    """Builds linear layers of the given sizes with ReLU between them and draws their weights.

    A linear layer draws its weights from the global generator of PyTorch when
    it is made; ``skip_init`` makes it without that draw. The weights are then
    drawn from the given generator as PyTorch draws them by default, layer by
    layer, the weights of a layer before its biases.
    """
    layers: list[nn.Module] = []
    for size_in, size_out in zip(sizes[:-1], sizes[1:], strict=True):
        if layers:
            layers.append(nn.ReLU())
        layers.append(nn.utils.skip_init(nn.Linear, size_in, size_out))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            bound = 1.0 / math.sqrt(layer.in_features)
            nn.init.kaiming_uniform_(layer.weight, a=_INITIALIZATION_SLOPE, generator=generator)
            nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
    return nn.Sequential(*layers)


def _scene_tensor(
    model: nn.Module, normalization: Normalization, x: np.ndarray, n: int
) -> tuple[np.ndarray, torch.Tensor]:
    """Checks one raw scene encoding and normalizes it for the device of a model.

    Returns:
        The encoding as an array of shape ``(encoding size,)`` and what the
        model is given of it, normalized, as a tensor of shape
        ``(1, normalization.input_size)`` on the device.

    Raises:
        ValueError: If ``n`` is below 1 or ``x`` is not one scene encoding.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    x = np.asarray(x, dtype=float)
    scene_size = encoding_size(normalization.dof)
    if x.shape != (scene_size,):
        raise ValueError(
            f"x must be one scene encoding of {scene_size} values, got an array of shape {x.shape}"
        )
    device = next(model.parameters()).device
    inputs = torch.as_tensor(normalization.normalize_inputs(x[None, :]), dtype=torch.float32)
    return x, inputs.to(device)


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
        self.layers = _linear_layers(
            [input_size, *self.hidden_sizes, (waypoints - 2) * dof], generator
        )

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
    latent_size = 0
    """The baseline has no latent variable: its noise has no values."""

    def __init__(self, network: PathNetwork, normalization: Normalization) -> None:
        """Wraps a network.

        Args:
            network: The network; its input is what the normalization makes of a scene.
            normalization: The normalization of the data the model is trained on.

        Raises:
            ValueError: If the network and the normalization are not for the
                same robot, or the input of the network is not a scene encoding.
        """
        super().__init__()
        if network.dof != normalization.dof or network.input_size != normalization.input_size:
            raise ValueError(
                f"a network with inputs of {network.input_size} values for {network.dof} joints "
                f"does not fit a normalization for {normalization.dof} joints and inputs of "
                f"{normalization.input_size} values"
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

    def loss_terms(
        self, inputs: torch.Tensor, targets: torch.Tensor, noise: torch.Tensor, kl_weight: float
    ) -> LossTerms:
        """The loss as every model reports it: the mean squared error, and no KL term.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.
            targets: Normalized inner waypoints of the expert paths, shape
                ``(n, K - 2, dof)``.
            noise: Not used: the baseline has no latent variable.
            kl_weight: Not used.

        Returns:
            The loss of ``loss`` as the total and as the reconstruction, and a
            KL divergence of zero.
        """
        del noise, kl_weight
        loss = self.loss(inputs, targets)
        return LossTerms(loss, loss, torch.zeros((), device=loss.device))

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
        x, inputs = _scene_tensor(self, self.normalization, x, n)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            outputs = self(inputs).cpu().numpy()
        self.train(was_training)
        return paths_from_outputs(self.normalization, x[None, :], outputs)


class PosteriorNetwork(nn.Module):
    """The encoder of the CVAE: from a scene and an expert path to a distribution of z.

    A fully connected network with ReLU between its layers. Its input is the
    normalized scene encoding with the normalized inner waypoints of the path
    appended; its output is the mean and the logarithm of the variance of a
    normal distribution of every latent dimension. It is used in training
    only: the paths of a trained model are decoded from draws of the prior.
    """

    def __init__(
        self,
        scene_size: int,
        hidden_sizes: Sequence[int],
        waypoints: int,
        dof: int,
        latent_size: int,
        generator: torch.Generator,
    ) -> None:
        """Builds the network and draws its weights.

        Args:
            scene_size: Number of values of what the model is given of a
                scene: the scene encoding, with derived values if any.
            hidden_sizes: Width of every hidden layer, at least one.
            waypoints: Number K of waypoints of a path; the network is given
                the K - 2 inner ones.
            dof: Number of joints.
            latent_size: Number of latent dimensions, at least 1.
            generator: Generator that the initial weights are drawn from.

        Raises:
            ValueError: If a size is too small for a network or a path.
        """
        super().__init__()
        sizes = (scene_size, dof, latent_size, *hidden_sizes)
        if not hidden_sizes or min(sizes) < 1:
            raise ValueError(
                f"an encoder needs a scene, joints, latent dimensions and hidden layers of at "
                f"least one value, got {scene_size} scene values, {dof} joints, {latent_size} "
                f"latent dimensions and hidden layers of {list(hidden_sizes)}"
            )
        if waypoints < _MIN_WAYPOINTS:
            raise ValueError(
                f"a path needs at least {_MIN_WAYPOINTS} waypoints for an inner one, "
                f"got {waypoints}"
            )
        self.scene_size = scene_size
        self.hidden_sizes = tuple(hidden_sizes)
        self.waypoints = waypoints
        self.dof = dof
        self.latent_size = latent_size
        self.layers = _linear_layers(
            [scene_size + (waypoints - 2) * dof, *self.hidden_sizes, 2 * latent_size], generator
        )

    def forward(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gives the posterior of z for some paths.

        Args:
            inputs: Normalized scene encodings, shape ``(n, scene size)``.
            targets: Normalized inner waypoints of the paths, shape
                ``(n, K - 2, dof)``.

        Returns:
            The mean and the logarithm of the variance of every latent
            dimension, each of shape ``(n, latent size)``.
        """
        joined = torch.cat([inputs, targets.reshape(len(targets), -1)], dim=1)
        mean, log_variance = self.layers(joined).chunk(2, dim=1)
        return mean, log_variance


class CvaeModel(nn.Module):
    """The conditional variational autoencoder: several different paths per scene.

    A latent variable z says which of the paths of a scene is meant. In
    training the encoder reads z off the expert path (the posterior) and the
    decoder, the network of the MSE baseline with z appended to its input,
    predicts the path from the scene and z. A trained model draws z from the
    prior, a standard normal distribution, so different draws give different
    paths, where the baseline gives the mean of all of them.

    The loss on a path is ``reconstruction + kl_weight * KL / D``: the mean
    squared error of the decoded waypoints, and the KL divergence from the
    posterior to the prior, summed over the latent dimensions [nats], divided
    by the number D of values that the decoder predicts for a path, so that
    the loss stays a mean per value like that of the baseline.
    """

    kind = "cvae"

    def __init__(
        self, encoder: PosteriorNetwork, decoder: PathNetwork, normalization: Normalization
    ) -> None:
        """Joins an encoder and a decoder.

        Args:
            encoder: The encoder.
            decoder: The decoder; its input is what the normalization makes of a scene,
                with z appended.
            normalization: The normalization of the data the model is trained on.

        Raises:
            ValueError: If the encoder, the decoder and the normalization are
                not for the same robot, path and scene encoding.
        """
        super().__init__()
        scene_size = normalization.input_size
        fits = (
            encoder.dof == decoder.dof == normalization.dof
            and encoder.waypoints == decoder.waypoints
            and encoder.scene_size == scene_size
            and decoder.input_size == scene_size + encoder.latent_size
        )
        if not fits:
            raise ValueError(
                f"an encoder for {encoder.scene_size} scene values, {encoder.dof} joints, "
                f"{encoder.waypoints} waypoints and {encoder.latent_size} latent dimensions and "
                f"a decoder with inputs of {decoder.input_size} values for {decoder.dof} joints "
                f"and {decoder.waypoints} waypoints do not fit each other and a normalization "
                f"for {normalization.dof} joints and scene inputs of {scene_size} values"
            )
        self.encoder = encoder
        self.decoder = decoder
        self.normalization = normalization

    @property
    def latent_size(self) -> int:
        """Number of dimensions of the latent variable z."""
        return self.encoder.latent_size

    def decode(self, inputs: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Predicts the inner waypoints of a path from its scene and a value of z.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.
            latent: Values of z, shape ``(n, latent size)``.

        Returns:
            Normalized inner waypoints, shape ``(n, K - 2, dof)``.
        """
        return self.decoder(torch.cat([inputs, latent], dim=1))

    def kl_per_dimension(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """The KL divergence from the posterior of some paths to the prior, by latent dimension.

        A dimension whose divergence is zero for every path carries nothing
        about the path: its posterior is the prior. If that holds for all
        dimensions, the posterior has collapsed and the decoder is a
        regression like the baseline.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.
            targets: Normalized inner waypoints of the paths, shape
                ``(n, K - 2, dof)``.

        Returns:
            The divergence of every path in every dimension [nats], shape
            ``(n, latent size)``, never negative.
        """
        mean, log_variance = self.encoder(inputs, targets)
        return 0.5 * (mean.square() + log_variance.exp() - log_variance - 1.0)

    def loss_terms(
        self, inputs: torch.Tensor, targets: torch.Tensor, noise: torch.Tensor, kl_weight: float
    ) -> LossTerms:
        """The loss of the CVAE on some paths, with the noise of z given.

        Args:
            inputs: Normalized scene encodings, shape ``(n, encoding size)``.
            targets: Normalized inner waypoints of the expert paths, shape
                ``(n, K - 2, dof)``.
            noise: Standard normal noise of shape ``(n, latent size)``: z is
                the mean of the posterior plus its standard deviation times
                the noise. With zeros z is the mean of the posterior, and the
                loss depends on no draw.
            kl_weight: Weight of the KL term, not negative.

        Returns:
            ``reconstruction + kl_weight * kl / D`` as the total, with D the
            number of predicted values of a path, and the two terms apart.
        """
        mean, log_variance = self.encoder(inputs, targets)
        latent = mean + (0.5 * log_variance).exp() * noise
        reconstruction = nn.functional.mse_loss(self.decode(inputs, latent), targets)
        divergence = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1.0)
        kl = divergence.sum(dim=1).mean()
        return LossTerms(reconstruction + kl_weight * kl / targets[0].numel(), reconstruction, kl)

    def reconstruct(self, x: np.ndarray, paths: np.ndarray) -> np.ndarray:
        """Decodes paths of one scene from the mean of their posterior, not from the prior.

        This is what the decoder can do when it is told which path is meant:
        the encoder reads z off each path, and the decoder is given the mean
        of that posterior. The paths of a trained model come from the prior
        (``sample``); the difference between the two is what the prior costs.

        Args:
            x: Raw scene encoding, shape ``(encoding size,)``; not normalized.
            paths: Paths of that scene, for example its expert paths, shape
                ``(m, K, dof)`` [rad]; ``m`` may be 0.

        Returns:
            The decoded paths, shape ``(m, K, dof)`` [rad], each from the
            start to the goal of ``x``, bit for bit.

        Raises:
            ValueError: If ``x`` is not one scene encoding, or the paths do
                not have K waypoints of the joints of the model.
        """
        x, inputs = _scene_tensor(self, self.normalization, x, 1)
        paths = np.asarray(paths, dtype=float)
        expected = (self.decoder.waypoints, self.decoder.dof)
        if paths.ndim != 3 or paths.shape[1:] != expected:  # noqa: PLR2004 - (m, K, dof)
            raise ValueError(
                f"paths must have the shape (m, {expected[0]}, {expected[1]}), got {paths.shape}"
            )
        count = len(paths)
        if count == 0:
            return paths
        scenes_raw = np.repeat(x[None, :], count, axis=0)
        targets = torch.as_tensor(
            self.normalization.normalize_targets(scenes_raw, paths), dtype=torch.float32
        ).to(inputs.device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            scenes = inputs.expand(count, -1)
            mean, _ = self.encoder(scenes, targets)
            outputs = self.decode(scenes, mean).cpu().numpy()
        self.train(was_training)
        return paths_from_outputs(self.normalization, scenes_raw, outputs)

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Returns candidate paths of the model for one scene, one per draw of z from the prior.

        Args:
            x: Raw scene encoding, shape ``(encoding size,)``; not normalized.
            n: Number of candidates that are wanted, at least 1.
            seed: Seed of the query: the values of z are drawn with it, on the
                CPU, so the same seed gives the same values of z on every
                device. The first ``m`` paths of a query for more are those
                of a query for ``m``, from the same values of z, up to the
                rounding of float32.

        Returns:
            Paths of shape ``(n, K, dof)`` [rad]. Every path starts at the
            start and ends at the goal of ``x``, bit for bit.

        Raises:
            ValueError: If ``n`` is below 1 or ``x`` is not one scene encoding.
        """
        x, inputs = _scene_tensor(self, self.normalization, x, n)
        # One row of noise after the other, so a query for fewer paths gets the first ones.
        generator = torch.Generator().manual_seed(seed)
        latent = torch.stack(
            [torch.randn(self.latent_size, generator=generator) for _ in range(n)]
        ).to(inputs.device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            outputs = self.decode(inputs.expand(n, -1), latent).cpu().numpy()
        self.train(was_training)
        return paths_from_outputs(self.normalization, np.repeat(x[None, :], n, axis=0), outputs)


PathModel = MseModel | CvaeModel
"""A model that the training loop trains and a checkpoint stores."""
