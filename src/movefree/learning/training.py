"""The training loop that both models share.

A model is a ``torch.nn.Module`` with a ``loss(inputs, targets)`` in
normalized units. The loop is plain minibatch training with Adam: every epoch
visits every training path once, in an order drawn from the batch-order
stream of the seed of the run, and ends with the loss on the validation paths.
Every few epochs the paths of the model are validated
(``movefree.learning.metrics``), and the model of the best of these epochs is
the one that the training returns.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from movefree.config import NetworkConfig, OptimizationConfig, ValidationConfig
from movefree.learning.data import Normalization, TrainingData
from movefree.learning.metrics import ValidationReport, selection_key
from movefree.learning.models import MseModel, PathNetwork
from movefree.learning.runtime import stream_seed
from movefree.scenes import encoding_size

BATCH_ORDER_STREAM = "batch_order"
"""Name of the stream of a run that the order of its batches is drawn from."""

INITIAL_WEIGHTS_STREAM = "initial_weights"
"""Name of the stream of a run that the initial weights of its model are drawn from."""


class TrainingError(RuntimeError):
    """Raised when a training run diverges: a loss is not a finite number."""


@dataclass(frozen=True)
class EpochRecord:
    """What one epoch gave.

    Attributes:
        epoch: Number of the epoch, from 1.
        train_loss: Mean of the loss over the training paths during the
            epoch, while the weights were changing, in normalized units.
        validation_loss: Loss on the validation paths after the epoch, in
            normalized units.
        validation: The rates of the validation pass after the epoch
            (``ValidationReport.rates``), or ``None`` for an epoch without one.
    """

    epoch: int
    train_loss: float
    validation_loss: float
    validation: Mapping[str, float] | None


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
        input_size=encoding_size(dof),
        hidden_sizes=network.hidden_sizes,
        waypoints=waypoints,
        dof=dof,
        generator=generator,
    )
    return MseModel(path_network, normalization).to(device)


def train(
    model: MseModel,
    data: TrainingData,
    optimization: OptimizationConfig,
    validation: ValidationConfig,
    validate: Callable[[MseModel], ValidationReport],
    seed: int,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> TrainingResult:
    """Trains a model and selects the epoch whose paths do best on the validation scenes.

    A validation pass runs after every ``validation.every_epochs`` epochs and
    after the last one. The selected epoch is the one with the highest
    any-of-N success rate; a tie is broken by the per-sample success rate and
    then by the earlier epoch (``movefree.learning.selection_key``). The loss
    selects nothing.

    Args:
        model: The model, on the device of the data. It is trained in place;
            when the training returns it holds the weights of the selected
            epoch and is in evaluation mode.
        data: The data of the run.
        optimization: Learning rate, batch size and number of epochs.
        validation: How often a validation pass runs.
        validate: Runs one validation pass of the model, for example a
            ``movefree.learning.Validator``.
        seed: Seed of the run; the order of the batches comes from its
            batch-order stream.
        on_epoch: Called with the record of every epoch as soon as it is done.

    Returns:
        The records of the epochs, the selected epoch and its validation pass.

    Raises:
        TrainingError: If the training or the validation loss of an epoch is
            not a finite number; the run has diverged.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization.learning_rate)
    # The order is drawn on the CPU, so that it is the same on every device.
    generator = torch.Generator().manual_seed(stream_seed(seed, BATCH_ORDER_STREAM))
    inputs, targets = data.train.inputs, data.train.targets
    count = len(inputs)
    history = []
    selected: tuple[int, ValidationReport, dict[str, torch.Tensor]] | None = None
    for epoch in range(1, optimization.epochs + 1):
        model.train()
        order = torch.randperm(count, generator=generator).to(inputs.device)
        summed = 0.0
        for first in range(0, count, optimization.batch_size):
            batch = order[first : first + optimization.batch_size]
            loss = model.loss(inputs[batch], targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            summed += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validation_loss = model.loss(data.validation.inputs, data.validation.targets).item()
        train_loss = summed / count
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
            if selected is None or selection_key(report) > selection_key(selected[1]):
                selected = (epoch, report, copy.deepcopy(model.state_dict()))
        record = EpochRecord(epoch, train_loss, validation_loss, rates)
        history.append(record)
        if on_epoch is not None:
            on_epoch(record)
    # The last epoch always has a pass, so an epoch is selected.
    selected_epoch, selected_report, selected_state = selected
    last_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(selected_state)
    model.eval()
    return TrainingResult(history, selected_epoch, selected_report, report, last_state)
