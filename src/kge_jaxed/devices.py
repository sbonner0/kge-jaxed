"""Helpers for resolving and moving JAX computations between devices."""

import jax

type DeviceLike = str | jax.Device | None


def resolve_device(device: DeviceLike = None) -> jax.Device:
    """
    Resolve a user-facing device value to a JAX device.

    String values accept a platform, or a platform and zero-based device index separated by a colon. For example,
    ``"cpu"``, ``"cuda"``, ``"gpu:0"``, and ``"cuda:1"`` are supported.

    :param device: Device instance, platform string, indexed platform string, or ``None`` for JAX's default device.
    :type device: str | jax.Device | None
    :return: Concrete JAX device used by the pipeline.
    :rtype: jax.Device
    :raises ValueError: If a device string is malformed or does not identify an available device.
    :raises TypeError: If ``device`` is neither a supported string nor a JAX device.
    """
    if device is None:
        return jax.device_put(0).device
    if isinstance(device, jax.Device):
        return device
    if not isinstance(device, str):
        raise TypeError("device must be a JAX device, a device string, or None")

    value = device.strip().lower()
    platform, separator, index_text = value.partition(":")
    if not platform or (separator and not index_text.isdigit()) or ":" in index_text:
        raise ValueError(f"Invalid device {device!r}. Expected 'platform' or 'platform:index'.")

    try:
        devices = jax.devices(platform)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"JAX backend/platform {platform!r} is not available.") from exc

    index = int(index_text) if separator else 0
    if index >= len(devices):
        raise ValueError(
            f"Device {device!r} is not available. Backend {platform!r} exposes indices 0 through {len(devices) - 1}."
        )
    return devices[index]
