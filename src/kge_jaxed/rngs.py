"""Utilities for consistent RNG handling across the project."""

import jax
from flax import nnx

from kge_jaxed.devices import DeviceLike, resolve_device


def make_base_key(seed: int, device: DeviceLike = None) -> jax.Array:
    """
    Create a process-safe base key from a seed on a requested device.

    :param seed: Seed used to create the key.
    :type seed: int
    :param device: JAX device or device string. ``None`` uses JAX's default device.
    :type device: DeviceLike, optional
    :return: Process-specific PRNG key.
    :rtype: jax.Array
    """
    resolved_device = resolve_device(device)
    with jax.default_device(resolved_device):
        base = jax.random.PRNGKey(int(seed))
        return jax.random.fold_in(base, jax.process_index())


def make_model_rngs(seed: int, device: DeviceLike = None) -> nnx.Rngs:
    """
    Create model RNG streams from a seed on a requested device.

    :param seed: Seed used to create the model key.
    :type seed: int
    :param device: JAX device or device string. ``None`` uses JAX's default device.
    :type device: DeviceLike, optional
    :return: Parameter and dropout RNG streams.
    :rtype: nnx.Rngs
    """
    resolved_device = resolve_device(device)
    with jax.default_device(resolved_device):
        key = make_base_key(seed, resolved_device)
        k_params, k_dropout = jax.random.split(key, 2)
        return nnx.Rngs(params=k_params, dropout=k_dropout)


class RngManager:
    """
    Derive initialization and per-step keys from one seed on a fixed device.

    :param seed: Seed used to create all managed keys.
    :type seed: int
    :param device: JAX device or device string. ``None`` uses JAX's default device.
    :type device: DeviceLike, optional
    """

    seed: int
    device: jax.Device
    base_key: jax.Array
    init_key: jax.Array
    train_key: jax.Array

    def __init__(self, seed: int, device: DeviceLike = None) -> None:
        self.seed = int(seed)
        self.device = resolve_device(device)
        with jax.default_device(self.device):
            self.base_key = make_base_key(self.seed, self.device)
            self.init_key, self.train_key = jax.random.split(self.base_key)

    def init_rngs(self) -> nnx.Rngs:
        """One-off RNGs for parameter initialization."""
        with jax.default_device(self.device):
            k_params, k_dropout, k_neg = jax.random.split(self.init_key, 3)
            return nnx.Rngs(params=k_params, dropout=k_dropout, neg=k_neg)

    def step_key(self, step: int, phase: int = 0) -> jax.Array:
        """Generate a key for a specific step and phase."""
        with jax.default_device(self.device):
            k = jax.random.fold_in(self.train_key, int(phase))
            return jax.random.fold_in(k, int(step))
