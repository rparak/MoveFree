"""Tests of the network and of the MSE baseline."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from movefree.learning import (
    MseModel,
    Normalization,
    PathNetwork,
    TrainingData,
    paths_from_outputs,
)
from movefree.scenes import encoding_size

DOF = 3
WAYPOINTS = 10
INPUT_SIZE = encoding_size(DOF)


def network(seed: int = 0, hidden_sizes: tuple[int, ...] = (16, 8)) -> PathNetwork:
    return PathNetwork(
        input_size=INPUT_SIZE,
        hidden_sizes=hidden_sizes,
        waypoints=WAYPOINTS,
        dof=DOF,
        generator=torch.Generator().manual_seed(seed),
    )


def weights(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([values.flatten() for values in module.state_dict().values()])


def test_network_maps_inputs_to_the_inner_waypoints_of_a_path() -> None:
    inputs = torch.zeros(5, INPUT_SIZE)

    outputs = network()(inputs)

    # K - 2 waypoints: the start and the goal are not predicted.
    assert outputs.shape == (5, WAYPOINTS - 2, DOF)
    assert outputs.dtype == torch.float32


def test_network_has_the_layers_of_its_sizes() -> None:
    linear = [layer for layer in network().layers if isinstance(layer, torch.nn.Linear)]

    assert [(layer.in_features, layer.out_features) for layer in linear] == [
        (INPUT_SIZE, 16),
        (16, 8),
        (8, (WAYPOINTS - 2) * DOF),
    ]
    # ReLU after every hidden layer, none after the last.
    kinds = [type(layer).__name__ for layer in network().layers]
    assert kinds == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]


def test_weights_are_a_function_of_the_seed_of_their_generator() -> None:
    assert torch.equal(weights(network(seed=3)), weights(network(seed=3)))
    assert not torch.equal(weights(network(seed=3)), weights(network(seed=4)))
    # The global generator of PyTorch changes nothing ...
    torch.manual_seed(0)
    first = weights(network(seed=3))
    torch.manual_seed(1)
    assert torch.equal(first, weights(network(seed=3)))


def test_building_a_network_draws_nothing_from_the_global_generator() -> None:
    torch.manual_seed(5)
    before = torch.get_rng_state()

    network(seed=3)

    # ... and is not moved on either, so nothing else that draws from it is changed.
    assert torch.equal(torch.get_rng_state(), before)


def test_weights_are_those_that_pytorch_draws_for_linear_layers_by_default() -> None:
    # The same layers made the usual way, their weights drawn from the global generator
    # with the seed that the generator of the network has.
    torch.manual_seed(11)
    usual = torch.nn.Sequential(
        torch.nn.Linear(INPUT_SIZE, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, (WAYPOINTS - 2) * DOF),
    )

    ours = network(seed=11)

    assert list(ours.layers.state_dict()) == list(usual.state_dict())
    for name, values in usual.state_dict().items():
        assert torch.equal(ours.layers.state_dict()[name], values)
    for layer in (layer for layer in ours.layers if isinstance(layer, torch.nn.Linear)):
        bound = 1.0 / math.sqrt(layer.in_features)
        assert layer.weight.abs().max() <= bound
        assert layer.bias.abs().max() <= bound


@pytest.mark.parametrize(
    ("sizes", "message"),
    [
        ({"hidden_sizes": ()}, "hidden layers of at least one value"),
        ({"hidden_sizes": (8, 0)}, "hidden layers of at least one value"),
        ({"input_size": 0}, "at least one value"),
        ({"dof": 0}, "at least one value"),
        ({"waypoints": 2}, "at least 3 waypoints"),
    ],
)
def test_network_refuses_sizes_that_make_no_network(sizes: dict, message: str) -> None:
    arguments = {
        "input_size": INPUT_SIZE,
        "hidden_sizes": (8,),
        "waypoints": WAYPOINTS,
        "dof": DOF,
        "generator": torch.Generator().manual_seed(0),
    }
    with pytest.raises(ValueError, match=message):
        PathNetwork(**(arguments | sizes))


def test_baseline_returns_one_path_whatever_number_is_asked_for(
    arm3_training_data: TrainingData,
) -> None:
    model = MseModel(network(), arm3_training_data.normalization)
    x = arm3_training_data.validation.paths.inputs[0]

    one = model.sample(x, 1, seed=0)
    many = model.sample(x, 16, seed=7)

    # m <= n, and for the baseline m = 1: the number of candidates is read from the result.
    assert one.shape == many.shape == (1, WAYPOINTS, DOF)
    assert one.dtype == np.float64
    # The baseline draws nothing: neither n nor the seed changes its path.
    assert np.array_equal(one, many)


def test_path_of_the_baseline_starts_and_ends_where_its_scene_does(
    arm3_training_data: TrainingData,
) -> None:
    model = MseModel(network(), arm3_training_data.normalization)
    scenes = np.concatenate(
        [arm3_training_data.train.paths.inputs, arm3_training_data.validation.paths.inputs]
    )
    # Starts and goals that no normalization gives back bit for bit after a round trip.
    odd = scenes.copy()
    odd[:, : 2 * DOF] = np.random.default_rng(0).uniform(-3.0, 3.0, size=(len(odd), 2 * DOF))
    for x in (*scenes, *odd):
        path = model.sample(x, 1, seed=0)[0]

        assert np.array_equal(path[0], x[:DOF])
        assert np.array_equal(path[-1], x[DOF : 2 * DOF])
        assert np.isfinite(path).all()
    normalization = arm3_training_data.normalization
    round_trip = normalization.denormalize_joints(normalization.normalize_joints(odd[:, :DOF]))
    assert not np.array_equal(round_trip, odd[:, :DOF])


def test_path_of_the_baseline_is_the_denormalized_output_of_its_network(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    model = MseModel(network(), normalization)
    split = arm3_training_data.validation
    with torch.no_grad():
        outputs = model(split.inputs).numpy()
    expected = paths_from_outputs(normalization, split.paths.inputs, outputs)

    for row, x in enumerate(split.paths.inputs):
        assert model.sample(x, 1, seed=0)[0] == pytest.approx(expected[row], abs=1e-6)
    # An untrained network does not return the expert path: the inner waypoints differ.
    assert not np.allclose(expected[:, 1:-1], split.paths.targets[:, 1:-1], atol=1e-3)


def test_sampling_leaves_the_mode_of_the_model_as_it_was(
    arm3_training_data: TrainingData,
) -> None:
    model = MseModel(network(), arm3_training_data.normalization)
    x = arm3_training_data.validation.paths.inputs[0]

    model.train()
    model.sample(x, 1, seed=0)
    assert model.training
    model.eval()
    model.sample(x, 1, seed=0)
    assert not model.training
    # No gradient is recorded for a sample.
    assert all(values.grad is None for values in model.parameters())


def test_loss_is_the_mean_squared_error_in_normalized_units(
    arm3_training_data: TrainingData,
) -> None:
    model = MseModel(network(), arm3_training_data.normalization)
    split = arm3_training_data.validation

    loss = model.loss(split.inputs, split.targets)

    with torch.no_grad():
        expected = ((model(split.inputs) - split.targets) ** 2).mean()
    assert loss.item() == pytest.approx(expected.item())
    assert loss.requires_grad


def test_baseline_refuses_what_is_not_one_scene_or_no_candidate(
    arm3_training_data: TrainingData,
) -> None:
    model = MseModel(network(), arm3_training_data.normalization)
    inputs = arm3_training_data.validation.paths.inputs

    for n in (0, -1):
        with pytest.raises(ValueError, match="n must be at least 1"):
            model.sample(inputs[0], n, seed=0)
    for not_one_scene in (inputs[:2], inputs[0, :-1]):
        with pytest.raises(ValueError, match="x must be one scene encoding of 33 values"):
            model.sample(not_one_scene, 1, seed=0)


def test_baseline_refuses_a_network_for_another_robot_or_another_input(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    two_joints = Normalization(
        joint_mean=np.zeros(2),
        joint_std=np.ones(2),
        obstacle_mean=normalization.obstacle_mean,
        obstacle_std=normalization.obstacle_std,
    )
    with pytest.raises(ValueError, match="does not fit a normalization for 2 joints"):
        MseModel(network(), two_joints)
    # A network whose input is more than a scene encoding is not the baseline.
    wider = PathNetwork(
        input_size=INPUT_SIZE + 4,
        hidden_sizes=(8,),
        waypoints=WAYPOINTS,
        dof=DOF,
        generator=torch.Generator().manual_seed(0),
    )
    with pytest.raises(ValueError, match="inputs of 37 values"):
        MseModel(wider, normalization)
