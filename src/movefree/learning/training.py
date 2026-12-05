"""The training loop that both models share.

A model is a ``torch.nn.Module`` with ``loss_terms(inputs, targets, noise,
kl_weight)`` in normalized units (``movefree.learning.models``). The loop is
plain minibatch training with Adam: every epoch visits every training path
once, in an order drawn from the batch-order stream of the seed of the run,
and ends with the loss on the validation paths. Every few epochs the paths of
the model are validated (``movefree.learning.metrics``), and the model of the
best of these epochs from which a model can be selected (``selectable``) is
the one that the training returns.

The noise of the latent variable of a CVAE is drawn here, from the
latent-noise stream of the seed, on the CPU; the MSE baseline has no latent
variable and its noise has no values, so nothing is drawn for it. The loss on
the validation paths is computed with a noise of zeros, at the mean of the
posterior, so that it depends on no draw. The weight of the KL term of an
epoch follows the warm-up of the training config (``kl_weight``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from movefree.config import (
    CvaeConfig,
    NetworkConfig,
    OptimizationConfig,
    TrainingConfig,
    ValidationConfig,
)
from movefree.learning.data import Normalization, TrainingData
from movefree.learning.metrics import ValidationReport, selection_key
from movefree.learning.models import (
    CvaeModel,
    MseModel,
    PathModel,
    PathNetwork,
    PosteriorNetwork,
)
from movefree.learning.runtime import stream_seed

BATCH_ORDER_STREAM = "batch_order"
"""Name of the stream of a run that the order of its batches is drawn from."""

INITIAL_WEIGHTS_STREAM = "initial_weights"
"""Name of the stream of a run that the initial weights of its model are drawn from."""

LATENT_NOISE_STREAM = "latent_noise"
"""Name of the stream of a run that the noise of the latent variable is drawn from in training."""


class TrainingError(RuntimeError):
    """Raised when a training run diverges: a loss is not a finite number."""


@dataclass(frozen=True)
class EpochRecord:
    """What one epoch gave.

    Attributes:
        epoch: Number of the epoch, from 1.
        train_loss: Mean of the loss over the training paths during the
            epoch, while the weights were changing, in normalized units. For
            the CVAE it holds the KL term with the weight of the epoch.
        validation_loss: Loss on the validation paths after the epoch, in
            normalized units; for the CVAE at the mean of the posterior and
            with the KL weight of the epoch.
        validation: The rates of the validation pass after the epoch
            (``ValidationReport.rates``), or ``None`` for an epoch without one.
        train_reconstruction: The mean squared error part of ``train_loss``.
        train_kl: Mean KL divergence from the posterior to the prior over
            the training paths during the epoch, summed over the latent
            dimensions [nats], without its weight; 0 for the MSE baseline.
        validation_reconstruction: The mean squared error part of
            ``validation_loss``.
        validation_kl: The same divergence on the validation paths after the
            epoch [nats].
        kl_weight: Weight of the KL term in this epoch; 0 for the MSE baseline.
    """

    epoch: int
    train_loss: float
    validation_loss: float
    validation: Mapping[str, float] | None
    train_reconstruction: float
    train_kl: float
    validation_reconstruction: float
    validation_kl: float
    kl_weight: float


@dataclass(frozen=True, eq=False)
class TrainingResult:
    """The outcome of a training.

    Attributes:
        history: One record per epoch.
        selected_epoch: The epoch whose model was selected; the model holds
            its weights when the training returns.
        selected_report: The validation pass of that epoch.
        last_report: The validation pass of the last epoch, which always has one.
        last_state: The weights after the last epoch (``Module.state_dict``),
            for a look at the model without the selection.
    """

    history: list[EpochRecord]
    selected_epoch: int
    selected_report: ValidationReport
    last_report: ValidationReport
    last_state: dict[str, torch.Tensor]


def build_mse_model(
    network: NetworkConfig,
    waypoints: int,
    normalization: Normalization,
    seed: int,
    device: torch.device,
) -> MseModel:
    """Builds an untrained MSE baseline.

    Args:
        network: Size of its network.
        waypoints: Number K of waypoints of a path.
        normalization: The normalization of the training data.
        seed: Seed of the run; the weights are drawn from its
            initial-weights stream.
        device: Device of the model.

    Returns:
        The model, on the device. The weights are drawn on the CPU, so they
        are the same on every device.
    """
    generator = torch.Generator().manual_seed(stream_seed(seed, INITIAL_WEIGHTS_STREAM))
    dof = normalization.dof
    path_network = PathNetwork(
        input_size=normalization.input_size,
        hidden_sizes=network.hidden_sizes,
        waypoints=waypoints,
        dof=dof,
        generator=generator,
    )
    return MseModel(path_network, normalization).to(device)


def build_cvae_model(
    network: NetworkConfig,
    cvae: CvaeConfig,
    waypoints: int,
    normalization: Normalization,
    seed: int,
    device: torch.device,
) -> CvaeModel:
    """Builds an untrained CVAE.

    Args:
        network: Size of its decoder, the network of the baseline with z
            appended to its input.
        cvae: Its latent variable and its encoder.
        waypoints: Number K of waypoints of a path.
        normalization: The normalization of the training data.
        seed: Seed of the run; the weights are drawn from its
            initial-weights stream, those of the decoder first.
        device: Device of the model.

    Returns:
        The model, on the device. The weights are drawn on the CPU, so they
        are the same on every device.
    """
    generator = torch.Generator().manual_seed(stream_seed(seed, INITIAL_WEIGHTS_STREAM))
    dof = normalization.dof
    decoder = PathNetwork(
        input_size=normalization.input_size + cvae.latent_size,
        hidden_sizes=network.hidden_sizes,
        waypoints=waypoints,
        dof=dof,
        generator=generator,
    )
    encoder = PosteriorNetwork(
        scene_size=normalization.input_size,
        hidden_sizes=cvae.encoder_hidden_sizes,
        waypoints=waypoints,
        dof=dof,
        latent_size=cvae.latent_size,
        generator=generator,
    )
    return CvaeModel(encoder, decoder, normalization).to(device)


def build_model(
    training: TrainingConfig, normalization: Normalization, device: torch.device
) -> PathModel:
    """Builds the untrained model of a training config.

    Args:
        training: The training config: the kind of the model, its sizes, the
            number of waypoints and the seed.
        normalization: The normalization of the training data.
        device: Device of the model.

    Returns:
        The MSE baseline or the CVAE, on the device.
    """
    waypoints, seed = training.data.waypoints, training.seed
    if training.cvae is not None:
        return build_cvae_model(
            training.network, training.cvae, waypoints, normalization, seed, device
        )
    return build_mse_model(training.network, waypoints, normalization, seed, device)


def kl_weight(cvae: CvaeConfig | None, epoch: int) -> float:
    """The weight of the KL term of the loss in one epoch.

    Args:
        cvae: The CVAE section of a training config, or ``None`` for a model
            without a latent variable.
        epoch: Number of the epoch, from 1.

    Returns:
        0 without a latent variable. Otherwise ``beta`` after the warm-up,
        and during it ``beta * epoch / beta_warmup_epochs``: a line from
        ``beta / beta_warmup_epochs`` in the first epoch to ``beta`` in the
        last epoch of the warm-up.
    """
    if cvae is None:
        return 0.0
    if epoch >= cvae.beta_warmup_epochs:
        return cvae.beta
    return cvae.beta * epoch / cvae.beta_warmup_epochs


def selectable(validation: ValidationConfig, cvae: CvaeConfig | None, epoch: int) -> bool:
    """Whether the model after an epoch can be selected.

    Args:
        validation: The validation section of a training config.
        cvae: The CVAE section of a training config, or ``None`` for a model
            without a latent variable.
        epoch: Number of the epoch, from 1.

    Returns:
        ``True`` from the first pass on with ``selection_start: first_pass``
        and for a model without a latent variable; with ``after_warmup``
        from the epoch on at which the KL weight has reached ``beta``
        (``kl_weight``), the last epoch of the warm-up.
    """
    if validation.selection_start == "first_pass" or cvae is None:
        return True
    return epoch >= cvae.beta_warmup_epochs


def train(
    model: PathModel,
    data: TrainingData,
    optimization: OptimizationConfig,
    validation: ValidationConfig,
    validate: Callable[[PathModel], ValidationReport],
    seed: int,
    on_epoch: Callable[[EpochRecord], None] | None = None,
    *,
    cvae: CvaeConfig | None = None,
) -> TrainingResult:
    """Trains a model and selects the epoch whose paths do best on the validation scenes.

    A validation pass runs after every ``validation.every_epochs`` epochs and
    after the last one. The selected epoch is the one with the highest
    any-of-N success rate among the passes from which a model can be selected
    (``validation.selection_start``: every pass, or for the CVAE only those
    at an epoch at which the warm-up of the KL weight has ended); a tie is
    broken by the per-sample success rate and then by the earlier epoch
    (``movefree.learning.selection_key``). The loss selects nothing.

    Args:
        model: The model, on the device of the data. It is trained in place;
            when the training returns it holds the weights of the selected
            epoch and is in evaluation mode.
        data: The data of the run.
        optimization: Learning rate, batch size and number of epochs.
        validation: How often a validation pass runs, and from which pass on a
            model can be selected.
        validate: Runs one validation pass of the model, for example a
            ``movefree.learning.Validator``.
        seed: Seed of the run; the order of the batches comes from its
            batch-order stream and the noise of a latent variable from its
            latent-noise stream.
        on_epoch: Called with the record of every epoch as soon as it is done.
        cvae: The CVAE section of the training config, for the weight of the
            KL term in every epoch; ``None`` for the MSE baseline.

    Returns:
        The records of the epochs, the selected epoch and its validation pass.

    Raises:
        TrainingError: If the training or the validation loss of an epoch is
            not a finite number; the run has diverged.
        ValueError: If the model and ``cvae`` do not belong together: a model
            with a latent variable without the section, the baseline with
            it, or another latent size than that of the section; or if not
            even the pass of the last epoch could be selected.
    """
    expected = 0 if cvae is None else cvae.latent_size
    if model.latent_size != expected:
        raise ValueError(
            f"a model with {model.latent_size} latent dimensions cannot be trained with "
            f"{'no cvae section' if cvae is None else f'a cvae section for {expected}'}: the "
            "weight of the KL term would not be that of the model"
        )
    if not selectable(validation, cvae, optimization.epochs):
        raise ValueError(
            f"no validation pass could be selected: the warm-up of {cvae.beta_warmup_epochs} "
            f"epochs does not end within the {optimization.epochs} epochs of the training"
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization.learning_rate)
    # The order is drawn on the CPU, so that it is the same on every device.
    generator = torch.Generator().manual_seed(stream_seed(seed, BATCH_ORDER_STREAM))
    # Drawn on the CPU as well, and moved to the device of the model.
    noise_generator = torch.Generator().manual_seed(stream_seed(seed, LATENT_NOISE_STREAM))
    inputs, targets = data.train.inputs, data.train.targets
    count = len(inputs)
    latent_size = model.latent_size
    # The loss on the validation paths is taken at the mean of the posterior.
    no_noise = torch.zeros((len(data.validation.inputs), latent_size), device=inputs.device)
    history = []
    selected: tuple[int, ValidationReport, dict[str, torch.Tensor]] | None = None
    for epoch in range(1, optimization.epochs + 1):
        model.train()
        weight = kl_weight(cvae, epoch)
        order = torch.randperm(count, generator=generator).to(inputs.device)
        # The loss, its reconstruction part and its KL divergence, summed over the paths.
        sums = [0.0, 0.0, 0.0]
        for first in range(0, count, optimization.batch_size):
            batch = order[first : first + optimization.batch_size]
            noise = torch.randn((len(batch), latent_size), generator=noise_generator)
            terms = model.loss_terms(inputs[batch], targets[batch], noise.to(inputs.device), weight)
            optimizer.zero_grad()
            terms.total.backward()
            optimizer.step()
            for index, term in enumerate(terms):
                sums[index] += term.item() * len(batch)
        model.eval()
        with torch.no_grad():
            of_validation = model.loss_terms(
                data.validation.inputs, data.validation.targets, no_noise, weight
            )
        train_loss, train_reconstruction, train_kl = (value / count for value in sums)
        validation_loss = of_validation.total.item()
        if not (math.isfinite(train_loss) and math.isfinite(validation_loss)):
            raise TrainingError(
                f"the training diverged in epoch {epoch}: train loss {train_loss}, "
                f"validation loss {validation_loss}"
            )
        rates = None
        if epoch % validation.every_epochs == 0 or epoch == optimization.epochs:
            report = validate(model)
            rates = report.rates()
            # Strictly better only: of two equal epochs the earlier one is kept.
            if selectable(validation, cvae, epoch) and (
                selected is None or selection_key(report) > selection_key(selected[1])
            ):
                selected = (epoch, report, copy.deepcopy(model.state_dict()))
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            validation_loss=validation_loss,
            validation=rates,
            train_reconstruction=train_reconstruction,
            train_kl=train_kl,
            validation_reconstruction=of_validation.reconstruction.item(),
            validation_kl=of_validation.kl.item(),
            kl_weight=weight,
        )
        history.append(record)
        if on_epoch is not None:
            on_epoch(record)
    # The last epoch always has a pass, and it is selectable (checked above), so an epoch
    # is selected.
    selected_epoch, selected_report, selected_state = selected
    last_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(selected_state)
    model.eval()
    return TrainingResult(history, selected_epoch, selected_report, report, last_state)
