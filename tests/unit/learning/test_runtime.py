"""Tests of the device and the seeds of a training run."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from movefree.learning import DeviceError, select_device, stream_seed


def test_cpu_is_always_there() -> None:
    assert select_device("cpu") == torch.device("cpu")


def test_gpu_is_given_only_where_it_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device("mps") == torch.device("mps")
    assert select_device("cuda") == torch.device("cuda")

    # Never another device than the config names: no fallback to the CPU.
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("mps", "cuda"):
        with pytest.raises(DeviceError, match=f"asks for the device '{name}'"):
            select_device(name)
    assert select_device("cpu") == torch.device("cpu")


def test_stream_seeds_are_the_same_in_every_process_and_on_every_machine() -> None:
    # Pinned: the first 63 bits of SHA-256 of "<seed>:<name>". A seed that came from
    # hash() of Python would differ from process to process.
    assert stream_seed(0, "batch_order") == 4467817385194904035
    assert stream_seed(7, "initial_weights") == 7003639695019239355


def test_stream_seed_depends_on_the_seed_and_the_name_only() -> None:
    assert stream_seed(0, "batch_order") == stream_seed(0, "batch_order")
    seeds = {
        stream_seed(seed, stream)
        for seed in (0, 1, 2)
        for stream in ("batch_order", "initial_weights", "a", "b")
    }
    assert len(seeds) == 12


def test_no_two_pairs_of_a_seed_and_a_name_share_their_entropy() -> None:
    # Pairs that one array of integers cannot tell apart: a large seed spills into the
    # name, and zero bytes at the end of a name are padding.
    pairs = [
        (5 + 97 * 2**32, "b"),
        (5, "ab"),
        (2**32, "x"),
        (0, "\x01x"),
        (3, "a"),
        (3, "a\x00"),
        (3, "a\x00\x00"),
        # The colon that separates seed and name belongs to the name only.
        (1, "2:a"),
        (12, ":a"),
        (1, ":2:a"),
    ]

    assert len({stream_seed(seed, stream) for seed, stream in pairs}) == len(pairs)


def test_stream_seed_is_accepted_by_both_kinds_of_generators() -> None:
    for seed in (0, 7, 2**40, 2**70):
        derived = stream_seed(seed, "batch_order")
        assert 0 <= derived < 2**63
        np.random.default_rng(derived)
        torch.Generator().manual_seed(derived)


def test_stream_seed_refuses_what_names_no_stream() -> None:
    with pytest.raises(ValueError, match="seed must not be negative"):
        stream_seed(-1, "batch_order")
    with pytest.raises(ValueError, match="name of a stream must not be empty"):
        stream_seed(0, "")
