"""What a training run needs besides its data: its device and its seeds."""

from __future__ import annotations

import hashlib

import torch

from movefree.config import Device

# A seed of 63 bits is one that NumPy and PyTorch generators both accept.
_SEED_BITS = 63
_SEED_BYTES = 8
_BITS_PER_BYTE = 8


class DeviceError(RuntimeError):
    """Raised when a machine does not have the device that a config names."""


def select_device(name: Device) -> torch.device:
    """Returns the device of a training config, if this machine has it.

    Args:
        name: ``cpu``, ``mps`` (the GPU of an Apple Silicon Mac) or ``cuda``
            (an NVIDIA GPU).

    Returns:
        The device.

    Raises:
        DeviceError: If the machine does not have the device. A run never
            falls back to another device than its config names.
    """
    available = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    if not available[name]:
        raise DeviceError(
            f"the training config asks for the device {name!r}, which this machine or this "
            "build of PyTorch does not have"
        )
    return torch.device(name)


def stream_seed(seed: int, stream: str) -> int:
    """Derives the seed of one source of randomness of a run.

    A run has one seed, and every source of randomness in it (the initial
    weights, the order of the batches, the samples of a latent variable, ...)
    draws from a stream of its own, so that no two of them share their random
    numbers and adding a source does not change the others.

    Args:
        seed: Seed of the run, not negative.
        stream: Name of the source, for example ``"batch_order"``.

    Returns:
        A seed that depends on both arguments and on nothing else, in
        ``[0, 2**63)``: valid for ``numpy.random.default_rng`` and for
        ``torch.Generator.manual_seed``. It is read from the SHA-256 hash of
        the seed in decimal digits, a colon and the name, a text that no other
        pair of a seed and a name gives.

    Raises:
        ValueError: If the seed is negative or the name is empty.
    """
    if seed < 0:
        raise ValueError(f"seed must not be negative, got {seed}")
    if not stream:
        raise ValueError("the name of a stream must not be empty")
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    word = int.from_bytes(digest[:_SEED_BYTES], "big")
    return word >> (_SEED_BYTES * _BITS_PER_BYTE - _SEED_BITS)
