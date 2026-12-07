"""Tests of the training loop that both models share."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from movefree.config import (
    CollisionConfig,
    NetworkConfig,
    OptimizationConfig,
    RobotConfig,
    ValidationConfig,
)
from movefree.learning import (
    BATCH_ORDER_STREAM,
    INITIAL_WEIGHTS_STREAM,
    EpochRecord,
    MseModel,
    PathNetwork,
    SceneOutcome,
    TrainingData,
    TrainingError,
    TrainingResult,
    ValidationReport,
    Validator,
    build_mse_model,
    stream_seed,
    train,
)

CPU = torch.device("cpu")
NETWORK = NetworkConfig(hidden_sizes=(32, 32))
OPTIMIZATION = OptimizationConfig(learning_rate=1e-3, batch_size=8, epochs=12)
VALIDATION = ValidationConfig(samples=3, every_epochs=5)
WAYPOINTS = 10


def report(*scenes: tuple[bool, ...]) -> ValidationReport:
    """A hand-made validation pass: for every scene, which of its samples succeed."""
    return ValidationReport(
        requested_samples=max(len(successes) for successes in scenes),
        scenes=tuple(
            SceneOutcome(
                scene_seed=seed,
                sample_success=successes,
                sample_classes=("left",) * len(successes),
                expert_classes=("left",),
                covered_classes=("left",) if any(successes) else (),
                length_ratio_same_class=None,
                length_ratio_shortest=None,
            )
            for seed, successes in enumerate(scenes)
        ),
    )


def unsolved(model: MseModel) -> ValidationReport:
    """A validation that finds no successful path; it selects the first epoch with a pass."""
    return report((False,))


def run(
    model: MseModel,
    data: TrainingData,
    optimization: OptimizationConfig = OPTIMIZATION,
    seed: int = 0,
    on_epoch: Callable[[EpochRecord], None] | None = None,
    validate: Callable[[MseModel], ValidationReport] = unsolved,
    validation: ValidationConfig = VALIDATION,
) -> TrainingResult:
    return train(model, data, optimization, validation, validate, seed, on_epoch)


def new_model(data: TrainingData, seed: int = 0) -> MseModel:
    return build_mse_model(NETWORK, WAYPOINTS, data.normalization, seed, CPU)


def weights(model: MseModel) -> torch.Tensor:
    return torch.cat([values.flatten() for values in model.state_dict().values()])


def test_model_is_built_for_the_robot_and_the_waypoints_of_the_data(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)

    assert model.network.input_size == arm3_training_data.train.inputs.shape[1]
    assert model.network.hidden_sizes == (32, 32)
    assert (model.network.waypoints, model.network.dof) == (WAYPOINTS, 3)
    assert model.normalization is arm3_training_data.normalization
    assert next(model.parameters()).device == CPU
    with torch.no_grad():
        outputs = model(arm3_training_data.train.inputs)
    assert outputs.shape == arm3_training_data.train.targets.shape


def test_initial_weights_come_from_their_stream_of_the_seed(
    arm3_training_data: TrainingData,
) -> None:
    assert torch.equal(
        weights(new_model(arm3_training_data, 5)), weights(new_model(arm3_training_data, 5))
    )
    assert not torch.equal(
        weights(new_model(arm3_training_data, 5)), weights(new_model(arm3_training_data, 6))
    )
    # The stream is named, and it is not the one of the batch order.
    assert INITIAL_WEIGHTS_STREAM != BATCH_ORDER_STREAM
    assert stream_seed(5, INITIAL_WEIGHTS_STREAM) != stream_seed(5, BATCH_ORDER_STREAM)
    by_hand = PathNetwork(
        input_size=arm3_training_data.train.inputs.shape[1],
        hidden_sizes=NETWORK.hidden_sizes,
        waypoints=WAYPOINTS,
        dof=3,
        generator=torch.Generator().manual_seed(stream_seed(5, INITIAL_WEIGHTS_STREAM)),
    )
    assert torch.equal(weights(new_model(arm3_training_data, 5).network), weights(by_hand))


def test_training_lowers_the_loss_on_the_training_paths(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)
    with torch.no_grad():
        before = model.loss(
            arm3_training_data.train.inputs, arm3_training_data.train.targets
        ).item()

    longer = dataclasses.replace(OPTIMIZATION, epochs=100)
    # A validation that finds every later pass better, so that the last epoch is selected.
    passes: list[int] = []

    def improving(candidate: MseModel) -> ValidationReport:
        passes.append(len(passes))
        return report(*[(index < len(passes),) for index in range(40)])

    history = run(model, arm3_training_data, longer, validate=improving).history

    with torch.no_grad():
        after = model.loss(arm3_training_data.train.inputs, arm3_training_data.train.targets).item()
    assert [record.epoch for record in history] == list(range(1, 101))
    assert after < 0.5 * before
    assert history[-1].train_loss < 0.5 * history[0].train_loss
    # The validation loss of an epoch is that of the model after the epoch.
    with torch.no_grad():
        validation = model.loss(
            arm3_training_data.validation.inputs, arm3_training_data.validation.targets
        ).item()
    assert history[-1].validation_loss == pytest.approx(validation)
    assert not model.training


def test_same_seed_gives_the_same_model_and_the_same_losses(
    arm3_training_data: TrainingData,
) -> None:
    runs = []
    for _ in range(2):
        model = new_model(arm3_training_data, seed=3)
        history = run(model, arm3_training_data, seed=3).history
        runs.append((weights(model), history))

    assert torch.equal(runs[0][0], runs[1][0])
    assert runs[0][1] == runs[1][1]


def test_order_of_the_batches_comes_from_its_stream_of_the_seed(
    arm3_training_data: TrainingData,
) -> None:
    # The same initial weights, trained with two seeds: only the batch order differs.
    trained = []
    for seed in (3, 4):
        model = new_model(arm3_training_data, seed=0)
        run(model, arm3_training_data, seed=seed)
        trained.append(weights(model))

    assert not torch.equal(trained[0], trained[1])


def test_every_epoch_visits_every_training_path_once(
    arm3_training_data: TrainingData, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = new_model(arm3_training_data)
    count = len(arm3_training_data.train.inputs)
    optimization = dataclasses.replace(OPTIMIZATION, batch_size=7, epochs=2)
    batches = []
    loss = MseModel.loss

    def record(self: MseModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.training:
            batches.append((inputs.clone(), targets.clone()))
        return loss(self, inputs, targets)

    monkeypatch.setattr(MseModel, "loss", record)

    run(model, arm3_training_data, optimization)

    per_epoch = -(-count // 7)
    assert len(batches) == 2 * per_epoch
    # Full batches and one rest; the inputs of a batch belong to its targets.
    assert sorted(len(inputs) for inputs, _ in batches[:per_epoch]) == sorted(
        [7] * (count // 7) + ([count % 7] if count % 7 else [])
    )
    rows = {tuple(row.tolist()) for row in arm3_training_data.train.targets.reshape(count, -1)}
    assert len(rows) == count
    for epoch in range(2):
        seen = torch.cat([targets for _, targets in batches[epoch * per_epoch :][:per_epoch]])
        assert {tuple(row.tolist()) for row in seen.reshape(count, -1)} == rows
    first_inputs, first_targets = batches[0]
    train_inputs, train_targets = arm3_training_data.train.inputs, arm3_training_data.train.targets
    for inputs_row, targets_row in zip(first_inputs, first_targets, strict=True):
        index = int((train_targets == targets_row).flatten(1).all(dim=1).nonzero()[0])
        assert torch.equal(train_inputs[index], inputs_row)
    # The two epochs go through the paths in different orders.
    assert not torch.equal(batches[0][1], batches[per_epoch][1])


def test_every_epoch_is_reported_as_soon_as_it_is_done(
    arm3_training_data: TrainingData,
) -> None:
    reported: list[EpochRecord] = []

    history = run(
        new_model(arm3_training_data), arm3_training_data, on_epoch=reported.append
    ).history

    assert reported == history
    assert all(record.train_loss > 0.0 and record.validation_loss > 0.0 for record in history)


def test_training_loss_of_an_epoch_is_the_mean_over_its_paths(
    arm3_training_data: TrainingData, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = len(arm3_training_data.train.inputs)
    # A batch size that leaves a rest, so that the batches do not weigh the same.
    optimization = dataclasses.replace(OPTIMIZATION, batch_size=7, epochs=2)
    assert count % 7
    batches: list[tuple[float, int]] = []
    loss = MseModel.loss

    def record(self: MseModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        value = loss(self, inputs, targets)
        if self.training:
            batches.append((value.item(), len(inputs)))
        return value

    monkeypatch.setattr(MseModel, "loss", record)

    history = run(new_model(arm3_training_data), arm3_training_data, optimization).history

    per_epoch = len(batches) // 2
    for epoch, epoch_record in enumerate(history):
        of_epoch = batches[epoch * per_epoch :][:per_epoch]
        assert sum(size for _, size in of_epoch) == count
        expected = sum(value * size for value, size in of_epoch) / count
        assert epoch_record.train_loss == pytest.approx(expected, rel=1e-12)
        # Not the plain mean of the batch losses, which the small last batch would skew.
        plain = sum(value for value, _ in of_epoch) / per_epoch
        assert epoch_record.train_loss != pytest.approx(plain, rel=1e-9)


def test_training_that_diverges_ends_with_an_error(arm3_training_data: TrainingData) -> None:
    diverging = dataclasses.replace(OPTIMIZATION, learning_rate=1e12, epochs=50)

    with pytest.raises(TrainingError, match="the training diverged in epoch"):
        run(new_model(arm3_training_data), arm3_training_data, diverging)


@pytest.mark.parametrize("in_training", [True, False])
def test_loss_that_is_not_a_number_ends_the_training_in_its_epoch(
    arm3_training_data: TrainingData, monkeypatch: pytest.MonkeyPatch, in_training: bool
) -> None:
    loss = MseModel.loss

    def broken(self: MseModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        value = loss(self, inputs, targets)
        # Not a number on the training paths only, or on the validation paths only.
        return value * float("nan") if self.training == in_training else value

    monkeypatch.setattr(MseModel, "loss", broken)
    reported: list[EpochRecord] = []

    with pytest.raises(TrainingError, match="the training diverged in epoch 1: .*nan"):
        run(new_model(arm3_training_data), arm3_training_data, on_epoch=reported.append)

    # An epoch that diverged is not reported as an epoch.
    assert reported == []


def test_validation_runs_every_few_epochs_and_after_the_last_one(
    arm3_training_data: TrainingData,
) -> None:
    seen = []

    def validate(model: MseModel) -> ValidationReport:
        # The paths of a model are validated in evaluation mode.
        seen.append(model.training)
        return report((True, False), (False, False))

    result = run(new_model(arm3_training_data), arm3_training_data, validate=validate)

    # 12 epochs, a pass after every 5: epochs 5 and 10, and the last one.
    with_pass = [record.epoch for record in result.history if record.validation is not None]
    assert with_pass == [5, 10, 12]
    assert seen == [False, False, False]
    assert result.history[4].validation == {
        "any_of_n_success": 0.5,
        "per_sample_success": 0.25,
        "class_coverage": 0.5,
    }
    assert result.history[0].validation is None


@pytest.mark.parametrize(
    ("passes", "selected_pass"),
    [
        # The highest any-of-N rate wins, also against a higher per-sample rate.
        ([((True, True), (False, False)), ((True, False), (True, False))], 1),
        # Equal any-of-N rates: the higher per-sample rate wins.
        ([((True, False), (False, False)), ((True, True), (False, False))], 1),
        ([((True, True), (False, False)), ((True, False), (False, False))], 0),
        # Equal in both: the earlier epoch is kept.
        ([((True, False),), ((True, False),), ((True, False),)], 0),
        ([((False, False),), ((True, False),), ((True, False),)], 1),
    ],
)
def test_epoch_with_the_best_paths_is_selected_and_its_weights_are_returned(
    arm3_training_data: TrainingData, passes: list, selected_pass: int
) -> None:
    optimization = dataclasses.replace(OPTIMIZATION, epochs=2 * len(passes))
    validation = ValidationConfig(samples=2, every_epochs=2)
    states = []

    def validate(model: MseModel) -> ValidationReport:
        states.append(weights(model).clone())
        return report(*passes[len(states) - 1])

    model = new_model(arm3_training_data)
    result = run(model, arm3_training_data, optimization, validate=validate, validation=validation)

    assert len(states) == len(passes)
    assert result.selected_epoch == 2 * (selected_pass + 1)
    assert result.selected_report == report(*passes[selected_pass])
    # The model holds the weights it had in the selected pass, not those of the last epoch.
    assert torch.equal(weights(model), states[selected_pass])
    # The weights and the pass of the last epoch are returned next to them, without a
    # selection: a look at the model as the training left it.
    last = torch.cat([values.flatten() for values in result.last_state.values()])
    assert torch.equal(last, states[-1])
    assert result.last_report == report(*passes[-1])
    assert list(result.last_state) == list(model.state_dict())
    assert len({tuple(state.tolist()) for state in states}) == len(states)
    assert not model.training


def test_loss_selects_nothing(arm3_training_data: TrainingData) -> None:
    # Every pass is equal, so the first epoch with a pass is selected, although the
    # validation loss is lower later on.
    optimization = dataclasses.replace(OPTIMIZATION, epochs=40)
    validation = ValidationConfig(samples=1, every_epochs=1)

    result = run(
        new_model(arm3_training_data), arm3_training_data, optimization, validation=validation
    )

    lowest = min(result.history, key=lambda record: record.validation_loss)
    assert result.selected_epoch == 1
    assert lowest.epoch > 1


def test_model_is_trained_and_selected_with_the_validation_of_its_paths(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    evaluation = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
    validator = Validator(
        arm3_training_data.validation_expert, arm3, evaluation, fixtures_root, samples=3, seed=0
    )
    model = new_model(arm3_training_data)

    result = run(model, arm3_training_data, validate=validator)

    assert result.selected_epoch in (5, 10, 12)
    report_of_model = validator(model)
    # The returned model is the selected one: validating it again gives its report.
    assert report_of_model == result.selected_report
    assert result.history[result.selected_epoch - 1].validation == result.selected_report.rates()
    # The baseline returns one path per scene, so the two rates coincide.
    assert result.selected_report.any_of_n_success == result.selected_report.per_sample_success
    assert 0.0 <= result.selected_report.any_of_n_success <= 1.0
