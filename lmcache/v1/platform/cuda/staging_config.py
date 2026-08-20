# SPDX-License-Identifier: Apache-2.0
"""Configuration helpers for CUDA transfer staging buffers."""

# Standard
import os


_GPU_STAGING_BATCH_SIZE_ENV = "LMCACHE_MP_GPU_STAGING_BATCH_SIZE"
_DEFAULT_GPU_STAGING_BATCH_SIZE = 4


def get_gpu_staging_batch_size() -> int:
    """Return the number of LMCache chunks allocated in the CUDA staging buffer.

    The staging batch controls transfer overlap and memory use only. It does not
    change the cache's token geometry or stored representation.

    Returns:
        A positive staging batch size.

    Raises:
        ValueError: If ``LMCACHE_MP_GPU_STAGING_BATCH_SIZE`` is not a positive
            integer.
    """
    raw_value = os.environ.get(
        _GPU_STAGING_BATCH_SIZE_ENV, str(_DEFAULT_GPU_STAGING_BATCH_SIZE)
    )
    try:
        batch_size = int(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{_GPU_STAGING_BATCH_SIZE_ENV} must be a positive integer, "
            f"got {raw_value!r}"
        ) from error
    if batch_size <= 0:
        raise ValueError(
            f"{_GPU_STAGING_BATCH_SIZE_ENV} must be a positive integer, "
            f"got {raw_value!r}"
        )
    return batch_size
