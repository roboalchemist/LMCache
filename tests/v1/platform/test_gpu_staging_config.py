# SPDX-License-Identifier: Apache-2.0
"""Tests for CUDA staging-buffer configuration."""

# Third Party
import pytest

# First Party
from lmcache.v1.platform.cuda.staging_config import get_gpu_staging_batch_size


def test_gpu_staging_batch_size_defaults_to_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The existing four-chunk staging behavior remains the default."""
    monkeypatch.delenv("LMCACHE_MP_GPU_STAGING_BATCH_SIZE", raising=False)
    assert get_gpu_staging_batch_size() == 4


def test_gpu_staging_batch_size_accepts_positive_integer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operators may reduce staging memory without changing cache semantics."""
    monkeypatch.setenv("LMCACHE_MP_GPU_STAGING_BATCH_SIZE", "1")
    assert get_gpu_staging_batch_size() == 1


@pytest.mark.parametrize("value", ["0", "-1", "not-an-integer"])
def test_gpu_staging_batch_size_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Invalid staging sizes fail before allocating a CUDA buffer."""
    monkeypatch.setenv("LMCACHE_MP_GPU_STAGING_BATCH_SIZE", value)
    with pytest.raises(ValueError, match="must be a positive integer"):
        get_gpu_staging_batch_size()
