"""The training loop that both models share.

A model is a ``torch.nn.Module`` with a ``loss(inputs, targets)`` in
normalized units. The loop is plain minibatch training with Adam: every epoch
visits every training path once, in an order drawn from the batch-order
stream of the seed of the run, and ends with the loss on the validation paths.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from movefree.config import NetworkConfig, OptimizationConfig
from movefree.learning.data import Normalization, TrainingData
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
    """The losses of one epoch, in normalized units.

    Attributes:
        epoch: Number of the epoch, from 1.
        train_loss: Mean of the loss over the training paths during the
            epoch, while the weights were changing.
        validation_loss: Loss on the validation paths after the epoch.
    """

    epoch: int
    train_loss: float
    validation_loss: float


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
    seed: int,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> list[EpochRecord]:
    """Trains a model on the training paths and measures it on the validation paths.

    Args:
        model: The model, on the device of the data. It is trained in place
            and left in evaluation mode.
        data: The data of the run.
        optimization: Learning rate, batch size and number of epochs.
        seed: Seed of the run; the order of the batches comes from its
            batch-order stream.
        on_epoch: Called with the record of every epoch as soon as it is done.

    Returns:
        One record per epoch.

    Raises:
        TrainingError: If the training or the validation loss of an epoch is
            not a finite number; the run has diverged.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization.learning_rate)
    # The order is drawn on the CPU, so that it is the same on every device.
    generator = torch.Generator().manual_seed(stream_seed(seed, BATCH_ORDER_STREAM))
    inputs, targets = data.train.inputs, data.train.targets
    count = len(inputs)
    records = []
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
        record = EpochRecord(epoch, summed / count, validation_loss)
        if not (math.isfinite(record.train_loss) and math.isfinite(record.validation_loss)):
            raise TrainingError(
                f"the training diverged in epoch {epoch}: train loss {record.train_loss}, "
                f"validation loss {record.validation_loss}"
            )
        records.append(record)
        if on_epoch is not None:
            on_epoch(record)
    return records
