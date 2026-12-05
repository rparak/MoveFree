"""Tests of the CVAE: its networks, its loss, its samples, its training and its checkpoint."""

from __future__ import annotations

import dataclasses
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from movefree.config import (
    CollisionConfig,
    CvaeConfig,
    NetworkConfig,
    OptimizationConfig,
    RobotConfig,
    TrainingConfig,
    TrainingDataConfig,
    ValidationConfig,
)
from movefree.learning import (
    INITIAL_WEIGHTS_STREAM,
    LATENT_NOISE_STREAM,
    CheckpointError,
    CvaeModel,
    EpochRecord,
    ExpertPaths,
    MseModel,
    Normalization,
    PathNetwork,
    PosteriorMeans,
    PosteriorNetwork,
    SceneOutcome,
    TensorSplit,
    TrainingData,
    TrainingResult,
    ValidationReport,
    Validator,
    build_cvae_model,
    build_model,
    build_mse_model,
    kl_weight,
    load_checkpoint,
    path_distances,
    paths_from_outputs,
    save_checkpoint,
    selectable,
    stream_seed,
    summarize_kl,
    summarize_sample_spread,
    train,
)
from movefree.scenes import encoding_size

CPU = torch.device("cpu")
DOF = 3
WAYPOINTS = 10
SCENE_SIZE = encoding_size(DOF)
LATENT = 3
NETWORK = NetworkConfig(hidden_sizes=(32, 32))
CVAE = CvaeConfig(
    latent_size=LATENT, encoder_hidden_sizes=(24, 16), beta=0.02, beta_warmup_epochs=4
)
OPTIMIZATION = OptimizationConfig(learning_rate=1e-3, batch_size=8, epochs=12)
VALIDATION = ValidationConfig(samples=3, every_epochs=6)
EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
UNSOLVED = ValidationReport(
    requested_samples=1,
    scenes=(SceneOutcome(0, (False,), ("left",), ("left",), (), None, None),),
)


def new_model(data: TrainingData, seed: int = 0, cvae: CvaeConfig = CVAE) -> CvaeModel:
    return build_cvae_model(NETWORK, cvae, WAYPOINTS, data.normalization, seed, CPU)


def weights(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([values.flatten() for values in model.state_dict().values()])


def fit(
    model: CvaeModel, data: TrainingData, cvae: CvaeConfig | None = CVAE, **changes: object
) -> TrainingResult:
    arguments = {"optimization": OPTIMIZATION, "validation": VALIDATION, "seed": 0} | changes
    return train(
        model,
        data,
        arguments["optimization"],
        arguments["validation"],
        lambda candidate: UNSOLVED,
        arguments["seed"],
        arguments.get("on_epoch"),
        cvae=cvae,
    )


def test_cvae_is_an_encoder_and_the_network_of_the_baseline_with_z_appended(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)

    assert (model.kind, model.latent_size) == ("cvae", LATENT)
    # The decoder: the layers of the baseline, with z next to the scene in its input.
    baseline = build_mse_model(NETWORK, WAYPOINTS, arm3_training_data.normalization, 0, CPU)
    decoder = [(layer.in_features, layer.out_features) for layer in model.decoder.layers[::2]]
    of_baseline = [
        (layer.in_features, layer.out_features) for layer in baseline.network.layers[::2]
    ]
    assert decoder == [(SCENE_SIZE + LATENT, 32), *of_baseline[1:]]
    # The encoder: from the scene and the inner waypoints to a mean and a log variance per
    # dimension, with ReLU between its layers and none after the last.
    encoder = model.encoder
    kinds = [type(layer).__name__ for layer in encoder.layers]
    assert kinds == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
    sizes = [(layer.in_features, layer.out_features) for layer in encoder.layers[::2]]
    assert sizes == [(SCENE_SIZE + (WAYPOINTS - 2) * DOF, 24), (24, 16), (16, 2 * LATENT)]
    split = arm3_training_data.validation
    mean, log_variance = encoder(split.inputs, split.targets)
    assert mean.shape == log_variance.shape == (len(split.inputs), LATENT)


def test_weights_of_the_cvae_come_from_the_initial_weights_stream_decoder_first(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    before = torch.random.get_rng_state()

    model = new_model(arm3_training_data, seed=5)

    # Nothing is drawn from the global generator of PyTorch.
    assert torch.equal(torch.random.get_rng_state(), before)
    generator = torch.Generator().manual_seed(stream_seed(5, INITIAL_WEIGHTS_STREAM))
    decoder = PathNetwork(SCENE_SIZE + LATENT, (32, 32), WAYPOINTS, DOF, generator)
    encoder = PosteriorNetwork(SCENE_SIZE, (24, 16), WAYPOINTS, DOF, LATENT, generator)
    assert torch.equal(weights(model.decoder), weights(decoder))
    assert torch.equal(weights(model.encoder), weights(encoder))
    assert torch.equal(weights(model), weights(new_model(arm3_training_data, seed=5)))
    assert not torch.equal(weights(model), weights(new_model(arm3_training_data, seed=6)))
    # The config chooses the model: with its section the CVAE, without it the baseline.
    data = TrainingDataConfig("d", "train", "validation", WAYPOINTS, "all", 1.0)
    config = TrainingConfig(
        "cvae", Path("r"), Path("c"), data, 5, "cpu", NETWORK, OPTIMIZATION, VALIDATION, CVAE
    )
    built = build_model(config, normalization, CPU)
    assert isinstance(built, CvaeModel) and torch.equal(weights(built), weights(model))
    baseline = TrainingConfig(
        "mse", Path("r"), Path("c"), data, 5, "cpu", NETWORK, OPTIMIZATION, VALIDATION
    )
    assert isinstance(build_model(baseline, normalization, CPU), MseModel)


def test_loss_is_the_squared_error_plus_the_weighted_kl_per_predicted_value(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)
    split = arm3_training_data.validation
    noise = torch.randn((len(split.inputs), LATENT), generator=torch.Generator().manual_seed(1))

    terms = model.loss_terms(split.inputs, split.targets, noise, 0.5)

    with torch.no_grad():
        mean, log_variance = model.encoder(split.inputs, split.targets)
        latent = mean + torch.exp(0.5 * log_variance) * noise
        decoded = model.decoder(torch.cat([split.inputs, latent], dim=1))
        reconstruction = ((decoded - split.targets) ** 2).mean()
        # By hand, per path: 0.5 * sum(mean^2 + variance - log variance - 1) [nats].
        kl = (0.5 * (mean**2 + log_variance.exp() - log_variance - 1.0)).sum(dim=1).mean()
    values = (WAYPOINTS - 2) * DOF
    assert terms.reconstruction.item() == pytest.approx(reconstruction.item(), rel=1e-5)
    assert terms.kl.item() == pytest.approx(kl.item(), rel=1e-5)
    assert terms.total.item() == pytest.approx(
        reconstruction.item() + 0.5 * kl.item() / values, rel=1e-5
    )
    assert terms.total.requires_grad
    # The divergence is never negative, and its parts by dimension add up to it.
    by_dimension = model.kl_per_dimension(split.inputs, split.targets)
    assert by_dimension.shape == (len(split.inputs), LATENT)
    assert torch.all(by_dimension >= 0.0)
    assert by_dimension.sum(dim=1).mean().item() == pytest.approx(kl.item(), rel=1e-5)
    # Without a weight the loss is the reconstruction; with zeros as the noise it is taken
    # at the mean of the posterior and depends on no draw.
    assert model.loss_terms(split.inputs, split.targets, noise, 0.0).total.item() == (
        pytest.approx(reconstruction.item(), rel=1e-5)
    )
    zeros = torch.zeros_like(noise)
    at_the_mean = model.loss_terms(split.inputs, split.targets, zeros, 0.5)
    with torch.no_grad():
        decoded = model.decoder(torch.cat([split.inputs, mean], dim=1))
    assert at_the_mean.reconstruction.item() == pytest.approx(
        ((decoded - split.targets) ** 2).mean().item(), rel=1e-5
    )
    assert at_the_mean.kl.item() == pytest.approx(terms.kl.item(), rel=1e-6)


def test_posterior_that_is_the_prior_has_no_divergence(arm3_training_data: TrainingData) -> None:
    model = new_model(arm3_training_data)
    with torch.no_grad():
        # A last layer of zeros: mean 0 and log variance 0 for every path.
        model.encoder.layers[-1].weight.zero_()
        model.encoder.layers[-1].bias.zero_()
    split = arm3_training_data.validation

    assert torch.all(model.kl_per_dimension(split.inputs, split.targets) == 0.0)
    terms = model.loss_terms(
        split.inputs, split.targets, torch.zeros(len(split.inputs), LATENT), 1.0
    )
    assert terms.kl.item() == 0.0
    assert terms.total.item() == terms.reconstruction.item()


def test_baseline_reports_its_loss_as_reconstruction_without_a_kl_term(
    arm3_training_data: TrainingData,
) -> None:
    model = build_mse_model(NETWORK, WAYPOINTS, arm3_training_data.normalization, 0, CPU)
    split = arm3_training_data.validation

    terms = model.loss_terms(split.inputs, split.targets, torch.zeros(len(split.inputs), 0), 0.7)

    assert model.latent_size == 0
    assert terms.total.item() == terms.reconstruction.item()
    assert terms.total.item() == model.loss(split.inputs, split.targets).item()
    assert terms.kl.item() == 0.0


def test_samples_of_a_scene_are_one_path_per_draw_of_z_from_the_prior(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)
    x = arm3_training_data.validation.paths.inputs[0]

    paths = model.sample(x, 5, seed=3)

    assert paths.shape == (5, WAYPOINTS, DOF)
    assert paths.dtype == np.float64
    # Every path starts at the start and ends at the goal of its scene, bit for bit.
    assert np.array_equal(paths[:, 0], np.repeat(x[None, :DOF], 5, axis=0))
    assert np.array_equal(paths[:, -1], np.repeat(x[None, DOF : 2 * DOF], 5, axis=0))
    # The same seed gives the same paths; another seed gives others; the paths differ
    # from each other; and a query for fewer paths gets the first ones, from the same
    # values of z (up to the rounding of float32, which can depend on the batch).
    assert np.array_equal(paths, model.sample(x, 5, seed=3))
    assert not np.allclose(paths, model.sample(x, 5, seed=4), atol=1e-3)
    assert len(np.unique(paths.round(3), axis=0)) == 5
    assert np.allclose(model.sample(x, 2, seed=3), paths[:2], atol=1e-5)
    # By hand: z drawn row by row from a generator of the seed, decoded and denormalized.
    generator = torch.Generator().manual_seed(3)
    latent = torch.stack([torch.randn(LATENT, generator=generator) for _ in range(5)])
    inputs = torch.as_tensor(
        arm3_training_data.normalization.normalize_inputs(x[None, :]), dtype=torch.float32
    ).expand(5, -1)
    with torch.no_grad():
        outputs = model.decode(inputs, latent).numpy()
    inner = arm3_training_data.normalization.denormalize_joints(outputs)
    assert np.allclose(paths[:, 1:-1], inner, atol=1e-6)
    # Sampling draws nothing from the global generator and leaves the mode as it was.
    before = torch.random.get_rng_state()
    model.train()
    model.sample(x, 2, seed=0)
    assert model.training
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize(
    ("x", "n", "message"),
    [
        (np.zeros(SCENE_SIZE), 0, "n must be at least 1"),
        (np.zeros(SCENE_SIZE + 1), 1, "x must be one scene encoding"),
        (np.zeros((2, SCENE_SIZE)), 1, "x must be one scene encoding"),
    ],
)
def test_cvae_refuses_what_is_not_one_scene_or_no_candidate(
    arm3_training_data: TrainingData, x: np.ndarray, n: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        new_model(arm3_training_data).sample(x, n, seed=0)


def test_cvae_refuses_networks_that_do_not_fit_each_other(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    generator = torch.Generator().manual_seed(0)
    encoder = PosteriorNetwork(SCENE_SIZE, (8,), WAYPOINTS, DOF, LATENT, generator)
    for decoder in (
        # No room for z, another number of waypoints, another robot.
        PathNetwork(SCENE_SIZE, (8,), WAYPOINTS, DOF, generator),
        PathNetwork(SCENE_SIZE + LATENT, (8,), WAYPOINTS + 1, DOF, generator),
        PathNetwork(SCENE_SIZE + LATENT, (8,), WAYPOINTS, DOF + 1, generator),
    ):
        with pytest.raises(ValueError, match="do not fit each other"):
            CvaeModel(encoder, decoder, normalization)
    for sizes, message in (
        ({"latent_size": 0}, "an encoder needs"),
        ({"hidden_sizes": ()}, "an encoder needs"),
        ({"waypoints": 2}, "at least 3 waypoints"),
    ):
        arguments = {
            "scene_size": SCENE_SIZE,
            "hidden_sizes": (8,),
            "waypoints": WAYPOINTS,
            "dof": DOF,
            "latent_size": LATENT,
        } | sizes
        with pytest.raises(ValueError, match=message):
            PosteriorNetwork(**arguments, generator=generator)


def test_weight_of_the_kl_term_rises_to_beta_over_the_warm_up() -> None:
    cvae = CvaeConfig(latent_size=2, encoder_hidden_sizes=(8,), beta=0.5, beta_warmup_epochs=4)

    assert [kl_weight(cvae, epoch) for epoch in range(1, 7)] == [0.125, 0.25, 0.375, 0.5, 0.5, 0.5]
    # Without a warm-up beta holds from the first epoch; a model without z has no weight.
    assert kl_weight(CvaeConfig(2, (8,), 0.5, 0), 1) == 0.5
    assert kl_weight(CvaeConfig(2, (8,), 0.5, 1), 1) == 0.5
    assert kl_weight(None, 3) == 0.0


def test_model_is_selectable_from_the_end_of_the_warm_up_if_the_config_says_so() -> None:
    after = ValidationConfig(samples=1, every_epochs=1, selection_start="after_warmup")
    first = ValidationConfig(samples=1, every_epochs=1)

    # The weight reaches beta in epoch 4, the last epoch of the warm-up (kl_weight).
    assert [selectable(after, CVAE, epoch) for epoch in (1, 3, 4, 5)] == [False, False, True, True]
    assert kl_weight(CVAE, 4) == CVAE.beta > kl_weight(CVAE, 3)
    assert all(selectable(first, CVAE, epoch) for epoch in (1, 3, 4))
    # A model without a latent variable has no warm-up to wait for.
    assert selectable(after, None, 1)
    assert selectable(after, dataclasses.replace(CVAE, beta_warmup_epochs=0), 1)


@pytest.mark.parametrize(
    ("selection_start", "selected_epoch"), [("first_pass", 2), ("after_warmup", 4)]
)
def test_better_pass_inside_the_warm_up_is_not_selected_after_warmup(
    arm3_training_data: TrainingData, selection_start: str, selected_epoch: int
) -> None:
    # Epoch 4 is the last epoch of the warm-up, the first one that can be selected.
    outcomes = {2: (True, True), 4: (True, False)}
    epochs = []

    def validate(model: CvaeModel) -> ValidationReport:
        epochs.append(len(epochs) + 1)
        successes = outcomes.get(epochs[-1], (False, False))
        return ValidationReport(
            requested_samples=2,
            scenes=(SceneOutcome(0, successes, ("left",) * 2, ("left",), (), None, None),),
        )

    validation = ValidationConfig(samples=2, every_epochs=1, selection_start=selection_start)
    optimization = dataclasses.replace(OPTIMIZATION, epochs=8)
    result = train(
        new_model(arm3_training_data),
        arm3_training_data,
        optimization,
        validation,
        validate,
        0,
        cvae=CVAE,
    )

    # Every pass runs and is recorded; only the choice among them changes.
    assert epochs == list(range(1, 9))
    assert all(record.validation is not None for record in result.history)
    assert result.selected_epoch == selected_epoch


def test_training_refuses_a_warm_up_after_which_no_pass_could_be_selected(
    arm3_training_data: TrainingData,
) -> None:
    validation = ValidationConfig(samples=1, every_epochs=5, selection_start="after_warmup")
    longer = dataclasses.replace(CVAE, beta_warmup_epochs=OPTIMIZATION.epochs + 1)

    with pytest.raises(ValueError, match="no validation pass could be selected"):
        fit(
            new_model(arm3_training_data, cvae=longer),
            arm3_training_data,
            longer,
            validation=validation,
        )
    # From the first pass on, the same warm-up trains as before.
    assert fit(
        new_model(arm3_training_data, cvae=longer), arm3_training_data, longer
    ).selected_epoch


def test_training_records_reconstruction_kl_and_weight_of_every_epoch(
    arm3_training_data: TrainingData,
) -> None:
    records: list[EpochRecord] = []

    result = fit(new_model(arm3_training_data), arm3_training_data, on_epoch=records.append)

    assert records == result.history and len(records) == OPTIMIZATION.epochs
    values = (WAYPOINTS - 2) * DOF
    for record in records:
        assert record.kl_weight == kl_weight(CVAE, record.epoch)
        # The loss is what it is made of, on the training and on the validation paths.
        assert record.train_loss == pytest.approx(
            record.train_reconstruction + record.kl_weight * record.train_kl / values, rel=1e-5
        )
        assert record.validation_loss == pytest.approx(
            record.validation_reconstruction + record.kl_weight * record.validation_kl / values,
            rel=1e-5,
        )
        assert record.train_kl > 0.0 and record.validation_kl > 0.0
        assert all(math.isfinite(value) for value in (record.train_loss, record.validation_loss))
    assert [record.kl_weight for record in records[:5]] == pytest.approx(
        [0.005, 0.01, 0.015, 0.02, 0.02]
    )
    # The training fits the paths: the reconstruction error falls.
    assert records[-1].train_reconstruction < records[0].train_reconstruction


def test_same_seed_gives_the_same_cvae_and_the_noise_comes_from_its_stream(
    arm3_training_data: TrainingData, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second, other = (new_model(arm3_training_data) for _ in range(3))
    before = torch.random.get_rng_state()

    history = fit(first, arm3_training_data).history

    # Nothing is drawn from the global generator of PyTorch in training.
    assert torch.equal(torch.random.get_rng_state(), before)
    assert fit(second, arm3_training_data).history == history
    assert torch.equal(weights(first), weights(second))
    # Another latent-noise stream, everything else the same: another model.
    original = stream_seed

    def shifted(seed: int, stream: str) -> int:
        return original(seed + (stream == LATENT_NOISE_STREAM), stream)

    monkeypatch.setattr("movefree.learning.training.stream_seed", shifted)
    assert fit(other, arm3_training_data).history != history
    assert not torch.equal(weights(first), weights(other))


def test_loss_on_the_validation_paths_depends_on_no_draw(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)

    record = fit(model, arm3_training_data, optimization=OptimizationConfig(1e-3, 8, 1)).history[-1]

    split = arm3_training_data.validation
    with torch.no_grad():
        zeros = torch.zeros(len(split.inputs), LATENT)
        terms = model.loss_terms(split.inputs, split.targets, zeros, record.kl_weight)
    assert record.validation_loss == pytest.approx(terms.total.item(), rel=1e-6)
    assert record.validation_kl == pytest.approx(terms.kl.item(), rel=1e-6)


STORED = {
    "epoch": 12,
    "validation": {"any_of_n_success": 0.5, "per_sample_success": 0.25, "class_coverage": 0.4},
    "training_config": {"model": "cvae", "seed": 0, "cvae": {"latent_size": LATENT, "beta": 0.02}},
    "dataset_name": "2026-12-01_1514_development",
    "dataset_version": "abc123",
    "git_commit": "0123456789abcdef0123456789abcdef01234567",
    "work_tree_modified": False,
}


def test_stored_cvae_gives_the_same_samples_without_the_dataset(
    arm3_training_data: TrainingData, tmp_path: Path
) -> None:
    model = new_model(arm3_training_data)
    fit(model, arm3_training_data)
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(path, model, **STORED)
    loaded = load_checkpoint(path, CPU)

    restored = loaded.model
    assert isinstance(restored, CvaeModel) and not restored.training
    assert restored.latent_size == LATENT
    assert restored.encoder.hidden_sizes == (24, 16)
    assert restored.decoder.hidden_sizes == (32, 32)
    assert torch.equal(weights(restored), weights(model))
    x = arm3_training_data.validation.paths.inputs[0]
    assert np.array_equal(restored.sample(x, 4, seed=2), model.sample(x, 4, seed=2))
    assert loaded.training_config == STORED["training_config"]
    # The file holds the sizes of both networks, with the scene encoding as the input size.
    content = torch.load(path, weights_only=True)
    assert content["model"] == "cvae"
    assert content["network"] == {
        "input_size": SCENE_SIZE,
        "latent_size": LATENT,
        "encoder_hidden_sizes": [24, 16],
        "hidden_sizes": [32, 32],
        "waypoints": WAYPOINTS,
        "dof": DOF,
    }
    # A file of the baseline has none of the sizes of a CVAE.
    baseline = build_mse_model(NETWORK, WAYPOINTS, arm3_training_data.normalization, 0, CPU)
    save_checkpoint(tmp_path / "baseline.pt", baseline, **STORED)
    assert sorted(torch.load(tmp_path / "baseline.pt", weights_only=True)["network"]) == [
        "dof",
        "hidden_sizes",
        "input_size",
        "waypoints",
    ]
    # A CVAE without the sizes of its encoder is not a checkpoint.
    del content["network"]["encoder_hidden_sizes"]
    torch.save(content, tmp_path / "broken.pt")
    with pytest.raises(CheckpointError, match="not what a checkpoint holds"):
        load_checkpoint(tmp_path / "broken.pt", CPU)


def test_kl_by_dimension_tells_a_used_dimension_from_one_at_the_prior(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)
    fit(model, arm3_training_data)
    paths = arm3_training_data.train.paths

    summary = summarize_kl(model, paths)

    split = arm3_training_data.train
    with torch.no_grad():
        expected = model.kl_per_dimension(split.inputs, split.targets).mean(dim=0)
    assert summary["paths"] == len(paths.targets)
    assert summary["per_dimension_nats"] == pytest.approx(expected.tolist(), rel=1e-5)
    assert summary["total_nats"] == pytest.approx(expected.sum().item(), rel=1e-5)
    assert summary["largest_share"] == pytest.approx(
        expected.max().item() / expected.sum().item(), rel=1e-5
    )
    assert not model.training
    # A dimension whose posterior is the prior for every path has no divergence: the rows
    # of the last layer that give its mean and its log variance are zero.
    with torch.no_grad():
        for row in (0, LATENT):
            model.encoder.layers[-1].weight[row].zero_()
            model.encoder.layers[-1].bias[row].zero_()
    silenced = summarize_kl(model, paths)
    assert silenced["per_dimension_nats"][0] == 0.0
    assert silenced["per_dimension_nats"][1:] == pytest.approx(
        summary["per_dimension_nats"][1:], rel=1e-5
    )
    # All of them at the prior: collapsed, and no share to name.
    with torch.no_grad():
        model.encoder.layers[-1].weight.zero_()
        model.encoder.layers[-1].bias.zero_()
    collapsed = summarize_kl(model, paths)
    assert collapsed["total_nats"] == 0.0 and collapsed["largest_share"] is None


class Spread:
    """A model whose samples are a stored path of the scene, pushed apart by ``step``."""

    def __init__(self, data: TrainingData, step: float) -> None:
        self.paths = data.train.paths
        self.step = step

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        row = int(np.flatnonzero((self.paths.inputs == x).all(axis=1))[0])
        samples = np.repeat(self.paths.targets[row][None], n, axis=0)
        # Sample i has its inner waypoints shifted by i steps in the first joint.
        samples[:, 1:-1, 0] += self.step * np.arange(n)[:, None]
        return samples


def test_spread_of_the_samples_of_a_scene_stands_next_to_that_of_the_expert(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    expert = ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.ones(len(paths.scene_seeds)),
        dataset_version=paths.dataset_version,
    )
    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=3, seed=0)
    model = Spread(arm3_training_data, step=0.01)
    report = validator(model)

    summary = summarize_sample_spread(validator, model, report, paths)

    scenes = len(validator.scene_seeds)
    assert (summary["scenes"], summary["scenes_with_one_path"]) == (scenes, 0)
    # Three samples 0.01 rad apart in one joint: pairs at 0.01, 0.02 and 0.01, mean 0.04 / 3,
    # and the same in joint space, in every scene.
    for name in ("mean_largest_joint_difference_rad", "mean_largest_waypoint_distance_rad"):
        of_samples = summary[name]["samples"]
        assert of_samples["min"] == pytest.approx(0.04 / 3.0)
        assert of_samples["max"] == pytest.approx(0.04 / 3.0)
    # The expert by hand, scene by scene: the mean over the pairs of its stored paths.
    means, ratios = [], []
    for seed in validator.scene_seeds:
        stored = paths.targets[paths.scene_seeds == seed]
        pairs = list(itertools.combinations(range(len(stored)), 2))
        if pairs:
            means.append(np.mean([path_distances(stored[a], stored[b])[0] for a, b in pairs]))
            ratios.append(0.04 / 3.0 / means[-1])
    of_expert = summary["mean_largest_joint_difference_rad"]
    assert of_expert["expert"]["median"] == pytest.approx(np.median(means))
    assert of_expert["ratio_of_samples_to_expert"]["median"] == pytest.approx(np.median(ratios))
    # The classes: those of the samples as the pass labels them, those of the expert.
    by_scene = [len(set(outcome.sample_classes)) for outcome in report.scenes]
    assert summary["mean_sample_classes"] == pytest.approx(np.mean(by_scene))
    assert sum(summary["sample_classes_per_scene"].values()) == scenes
    assert summary["mean_expert_classes"] == pytest.approx(
        np.mean([len(outcome.expert_classes) for outcome in report.scenes])
    )
    assert summary["scenes_left_out"] == 0
    # The classes among the successful samples are those of free paths, as the expert's are.
    successful = [
        len({name for name, ok in zip(o.sample_classes, o.sample_success, strict=True) if ok})
        for o in report.scenes
    ]
    assert summary["mean_successful_sample_classes"] == pytest.approx(np.mean(successful))
    assert sum(summary["successful_sample_classes_per_scene"].values()) == scenes
    # A model that returns the same path every time: every scene has one path only.
    same = Spread(arm3_training_data, step=0.0)
    collapsed = summarize_sample_spread(validator, same, validator(same), paths)
    assert collapsed["scenes_with_one_path"] == scenes
    assert collapsed["mean_largest_joint_difference_rad"]["samples"]["max"] == 0.0
    # One sample per scene: no spread to measure.
    single = Validator(expert, arm3, EVALUATION, fixtures_root, samples=1, seed=0)
    alone = summarize_sample_spread(single, same, single(same), paths)
    assert alone["scenes"] == 0
    assert alone["mean_largest_joint_difference_rad"]["samples"] is None


class Broken(Spread):
    """Samples with a value that is not a number in the scenes of ``seeds``."""

    def __init__(self, data: TrainingData, seeds: tuple[int, ...]) -> None:
        super().__init__(data, step=0.01)
        self.seeds = seeds

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        samples = super().sample(x, n, seed)
        row = int(np.flatnonzero((self.paths.inputs == x).all(axis=1))[0])
        if int(self.paths.scene_seeds[row]) in self.seeds:
            samples[0, 2, 0] = np.nan
        return samples


def test_spread_leaves_out_what_cannot_be_measured_and_says_so(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    expert = ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.ones(len(paths.scene_seeds)),
        dataset_version=paths.dataset_version,
    )
    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=3, seed=0)
    first, second, third = validator.scene_seeds[:3]
    scenes = len(validator.scene_seeds)
    # Scene one: a sample that is not finite. It is left out of the spread and counted,
    # and its sample without a label is no class of its own.
    model = Broken(arm3_training_data, seeds=(first,))
    report = validator(model)
    # Scene two: one stored expert path only. Scene three: its expert paths all the same.
    in_second = np.flatnonzero(paths.scene_seeds == second)
    in_third = np.flatnonzero(paths.scene_seeds == third)
    keep = np.ones(len(paths.scene_seeds), dtype=bool)
    keep[in_second[1:]] = False
    targets = paths.targets.copy()
    targets[in_third] = targets[in_third[0]]
    stored = dataclasses.replace(
        paths,
        inputs=paths.inputs[keep],
        targets=targets[keep],
        passages=paths.passages[keep],
        scene_seeds=paths.scene_seeds[keep],
        planner_seeds=paths.planner_seeds[keep],
    )

    summary = summarize_sample_spread(validator, model, report, stored)

    assert (summary["scenes"], summary["scenes_left_out"]) == (scenes - 1, 1)
    distances = summary["mean_largest_joint_difference_rad"]
    # The expert has a spread in every measured scene but the one with a single path, and
    # a ratio in every one of those but the one whose paths are all the same.
    assert distances["expert"]["min"] == 0.0
    assert distances["ratio_of_samples_to_expert"]["max"] < math.inf
    measured = [seed for seed in validator.scene_seeds if seed != first]
    with_expert = [seed for seed in measured if seed != second]
    expected = []
    for seed in with_expert:
        of_scene = stored.targets[stored.scene_seeds == seed]
        pairs = itertools.combinations(range(len(of_scene)), 2)
        expected.append(np.mean([path_distances(of_scene[a], of_scene[b])[0] for a, b in pairs]))
    assert distances["expert"]["median"] == pytest.approx(np.median(expected))
    ratios = [0.04 / 3.0 / value for value in expected if value > 0.0]
    assert len(ratios) == len(expected) - 1
    assert distances["ratio_of_samples_to_expert"]["median"] == pytest.approx(np.median(ratios))
    # The scene with the broken sample: its two labelled samples count, the third does not.
    broken = next(outcome for outcome in report.scenes if outcome.scene_seed == first)
    assert broken.sample_classes[0] == "not_labelled"
    by_scene = [
        len({name for name in outcome.sample_classes if name != "not_labelled"})
        for outcome in report.scenes
    ]
    assert summary["mean_sample_classes"] == pytest.approx(np.mean(by_scene))


def test_model_and_its_kl_weight_must_belong_together(arm3_training_data: TrainingData) -> None:
    baseline = build_mse_model(NETWORK, WAYPOINTS, arm3_training_data.normalization, 0, CPU)
    cvae = new_model(arm3_training_data)
    other = CvaeConfig(
        latent_size=LATENT + 1, encoder_hidden_sizes=(8,), beta=0.1, beta_warmup_epochs=0
    )
    before = weights(cvae).clone()

    # A CVAE without its section would be trained without a KL term, the baseline with a
    # section would record a weight it does not have.
    with pytest.raises(ValueError, match="3 latent dimensions .* no cvae section"):
        fit(cvae, arm3_training_data, cvae=None)
    with pytest.raises(ValueError, match="0 latent dimensions .* a cvae section for 3"):
        fit(baseline, arm3_training_data, cvae=CVAE)
    with pytest.raises(ValueError, match="3 latent dimensions .* a cvae section for 4"):
        fit(cvae, arm3_training_data, cvae=other)
    # Nothing was trained.
    assert torch.equal(weights(cvae), before)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"network": {"latent_size": LATENT + 1}}, "not what a checkpoint holds"),
        ({"network": {"latent_size": 0}}, "not what a checkpoint holds"),
        ({"network": {"encoder_hidden_sizes": [24]}}, "not what a checkpoint holds"),
        ({"model": "mse"}, "not what a checkpoint holds"),
        ({"model": "vae"}, "unknown kind 'vae'"),
    ],
)
def test_content_that_is_not_a_cvae_is_refused(
    arm3_training_data: TrainingData, tmp_path: Path, change: dict, message: str
) -> None:
    save_checkpoint(tmp_path / "checkpoint.pt", new_model(arm3_training_data), **STORED)
    content = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    for key, value in change.items():
        content[key] = content[key] | value if isinstance(value, dict) else value
    torch.save(content, tmp_path / "changed.pt")

    with pytest.raises(CheckpointError, match=message):
        load_checkpoint(tmp_path / "changed.pt", CPU)


def test_paths_are_decoded_from_the_mean_of_their_posterior(
    arm3_training_data: TrainingData,
) -> None:
    model = new_model(arm3_training_data)
    fit(model, arm3_training_data)
    paths = arm3_training_data.train.paths
    rows = np.flatnonzero(paths.scene_seeds == paths.scene_seeds[0])
    x = paths.inputs[rows[0]]

    decoded = model.reconstruct(x, paths.targets[rows])

    assert decoded.shape == paths.targets[rows].shape
    # From the start to the goal of the scene, bit for bit.
    assert np.array_equal(decoded[:, 0], paths.targets[rows][:, 0])
    assert np.array_equal(decoded[:, -1], paths.targets[rows][:, -1])
    # By hand: the encoder gives the mean, the decoder is given it.
    split = arm3_training_data.train
    with torch.no_grad():
        mean, _ = model.encoder(split.inputs[rows], split.targets[rows])
        outputs = model.decode(split.inputs[rows], mean).numpy()
    inner = arm3_training_data.normalization.denormalize_joints(outputs)
    assert np.allclose(decoded[:, 1:-1], inner, atol=1e-6)
    # Nothing is drawn, the mode stays, and a path given twice is decoded twice the same.
    before = torch.random.get_rng_state()
    model.train()
    twice = model.reconstruct(x, paths.targets[rows[[0, 0]]])
    assert model.training and torch.equal(torch.random.get_rng_state(), before)
    assert np.allclose(twice[0], twice[1], atol=1e-6)
    model.eval()
    # No path of the scene: no path back. Paths of another shape are refused.
    assert model.reconstruct(x, paths.targets[:0]).shape == (0, WAYPOINTS, DOF)
    for wrong in (paths.targets[rows][:, :-1], paths.targets[rows][0], np.zeros((1, WAYPOINTS, 2))):
        with pytest.raises(ValueError, match="paths must have the shape"):
            model.reconstruct(x, wrong)
    with pytest.raises(ValueError, match="x must be one scene encoding"):
        model.reconstruct(x[:-1], paths.targets[rows])


def test_decoder_at_the_posterior_mean_is_validated_like_a_model(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    model = new_model(arm3_training_data)
    fit(model, arm3_training_data)
    paths = arm3_training_data.train.paths
    expert = ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.ones(len(paths.scene_seeds)),
        dataset_version=paths.dataset_version,
    )
    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=8, seed=0)
    sampler = PosteriorMeans(model, paths)

    report = validator(sampler)

    # One path per expert path of the scene, each the reconstruction of that path, whatever
    # the seed; of more expert paths than are asked for, the first ones.
    for outcome in report.scenes:
        rows = np.flatnonzero(paths.scene_seeds == outcome.scene_seed)
        x = paths.inputs[rows[0]]
        assert len(outcome.sample_success) == len(rows)
        expected = model.reconstruct(x, paths.targets[rows])
        assert np.array_equal(sampler.sample(x, 8, seed=1), expected)
        assert np.array_equal(sampler.sample(x, 8, seed=2), expected)
        # The same path from a smaller batch, up to the rounding of float32.
        assert np.allclose(sampler.sample(x, 1, seed=0), expected[:1], atol=1e-5)
    # A scene that the paths do not hold has no reconstruction.
    unknown = paths.inputs[0].copy()
    unknown[0] += 0.5
    assert sampler.sample(unknown, 8, seed=0).shape == (0, WAYPOINTS, DOF)
    assert 0.0 <= report.per_sample_success <= report.any_of_n_success <= 1.0


def test_models_of_offsets_train_sample_and_come_back_from_a_checkpoint(
    arm3_training_data: TrainingData, tmp_path: Path
) -> None:
    paths = arm3_training_data.train.paths
    normalization = Normalization.fit(paths, "offsets")

    def tensors(split: TensorSplit) -> TensorSplit:
        targets = normalization.normalize_targets(split.paths.inputs, split.paths.targets)
        return dataclasses.replace(split, targets=torch.as_tensor(targets, dtype=torch.float32))

    data = dataclasses.replace(
        arm3_training_data,
        train=tensors(arm3_training_data.train),
        validation=tensors(arm3_training_data.validation),
        normalization=normalization,
    )
    x = paths.inputs[0]
    straight = np.linspace(x[:DOF], x[DOF : 2 * DOF], WAYPOINTS)
    for index, model in enumerate(
        (
            build_cvae_model(NETWORK, CVAE, WAYPOINTS, normalization, 0, CPU),
            build_mse_model(NETWORK, WAYPOINTS, normalization, 0, CPU),
        )
    ):
        is_cvae = isinstance(model, CvaeModel)
        history = fit(model, data, cvae=CVAE if is_cvae else None).history
        assert history[-1].train_reconstruction < history[0].train_reconstruction

        samples = model.sample(x, 3, seed=1)

        # Paths from the start to the goal, bit for bit, built around the straight motion:
        # the inner waypoints are the straight motion plus the denormalized outputs.
        assert np.array_equal(samples[:, 0], np.repeat(x[None, :DOF], len(samples), axis=0))
        assert np.array_equal(samples[:, -1], np.repeat(x[None, DOF : 2 * DOF], len(samples), 0))
        away = samples[:, 1:-1] - straight[1:-1]
        assert np.all(np.isfinite(away)) and np.abs(away).max() > 1e-6
        # The checkpoint holds the statistics of the offsets, and the model comes back as one
        # that predicts offsets, with the same paths.
        file = tmp_path / f"offsets_{index}.pt"
        save_checkpoint(file, model, **STORED)
        content = torch.load(file, weights_only=True)
        assert sorted(content["normalization"]) == [
            "joint_mean",
            "joint_std",
            "obstacle_mean",
            "obstacle_std",
            "offset_mean",
            "offset_std",
        ]
        restored = load_checkpoint(file, CPU).model
        assert restored.normalization.target == "offsets"
        assert np.array_equal(restored.sample(x, 3, seed=1), samples)
        if is_cvae:
            rows = np.flatnonzero(paths.scene_seeds == paths.scene_seeds[0])
            decoded = model.reconstruct(x, paths.targets[rows])
            assert np.array_equal(decoded[:, 0], paths.targets[rows][:, 0])
            assert np.array_equal(restored.reconstruct(x, paths.targets[rows]), decoded)
            # By hand: the encoder is given the offsets of the paths, as in training, not
            # their joint angles; the decoder is given the mean of its posterior.
            scenes = np.repeat(x[None, :], len(rows), axis=0)
            offsets = torch.as_tensor(
                normalization.normalize_targets(scenes, paths.targets[rows]), dtype=torch.float32
            )
            assert torch.equal(offsets, data.train.targets[rows])
            with torch.no_grad():
                mean, _ = model.encoder(data.train.inputs[rows], offsets)
                outputs = model.decode(data.train.inputs[rows], mean).numpy()
            assert np.array_equal(decoded, paths_from_outputs(normalization, scenes, outputs))
            as_angles = torch.as_tensor(
                normalization.normalize_joints(paths.targets[rows][:, 1:-1]), dtype=torch.float32
            )
            assert not torch.allclose(as_angles, offsets, atol=1e-3)
            # The divergence is that of the training tensors, which hold offsets.
            with torch.no_grad():
                expected = model.kl_per_dimension(data.train.inputs, data.train.targets)
            assert summarize_kl(model, paths)["total_nats"] == pytest.approx(
                expected.sum(dim=1).mean().item(), rel=1e-5
            )
    # A model of joint angles has no such statistics in its file, as before.
    plain = build_mse_model(NETWORK, WAYPOINTS, arm3_training_data.normalization, 0, CPU)
    save_checkpoint(tmp_path / "absolute.pt", plain, **STORED)
    content = torch.load(tmp_path / "absolute.pt", weights_only=True)
    assert sorted(content["normalization"]) == [
        "joint_mean",
        "joint_std",
        "obstacle_mean",
        "obstacle_std",
    ]
    assert load_checkpoint(tmp_path / "absolute.pt", CPU).model.normalization.target == "absolute"
    # Half of the statistics of the offsets, a value that no normalization has, statistics
    # of another shape, and a deviation that nothing can be divided by: all refused.
    content = torch.load(tmp_path / "offsets_0.pt", weights_only=True)
    cases = {
        "half": ("offset_std", None, "not what a checkpoint holds"),
        "extra": ("extra", content["normalization"]["joint_mean"], "unknown value"),
        "shape": ("offset_std", torch.ones(DOF + 1, dtype=torch.float64), "must be finite with"),
        "zero": ("offset_std", torch.zeros(DOF, dtype=torch.float64), "must be positive"),
        "missing": ("joint_mean", None, "lacks the value"),
    }
    for name, (field, value, message) in cases.items():
        broken = dict(content) | {"normalization": dict(content["normalization"])}
        if value is None:
            del broken["normalization"][field]
        else:
            broken["normalization"][field] = value
        torch.save(broken, tmp_path / f"{name}.pt")
        with pytest.raises(CheckpointError, match=message):
            load_checkpoint(tmp_path / f"{name}.pt", CPU)
