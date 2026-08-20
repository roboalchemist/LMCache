# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass
from unittest.mock import patch

# Third Party
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheSpecKind

# First Party
from lmcache.integration.vllm.kv_cache_group_edits import (
    apply_kv_cache_group_edits,
)


@dataclass
class _AttentionSpec:
    block_size: int
    page_size_bytes: int
    compress_ratio: int = 1
    tq_slot_size: int = 0


@dataclass
class _CacheGroup:
    layer_names: list[str]
    kv_cache_spec: _AttentionSpec


@dataclass
class _CacheConfig:
    kv_cache_groups: list[_CacheGroup]
    has_mamba_layers: bool = True


@pytest.mark.parametrize(
    ("layout", "dtype"),
    [
        pytest.param("NHD", torch.uint8, id="nhd-fp8-bytes"),
        pytest.param("HND", torch.uint8, id="hnd-fp8-bytes"),
        pytest.param("NHD", torch.bfloat16, id="nhd-bf16"),
        pytest.param("HND", torch.bfloat16, id="hnd-bf16"),
    ],
)
def test_subpaged_fused_attention_logical_page_view(
    layout: str, dtype: torch.dtype
) -> None:
    """A logical block ID must round-trip every fused-attention kernel page."""
    logical_block_size = 6
    kernel_block_size = 2
    ratio = logical_block_size // kernel_block_size
    num_logical_blocks = 2
    num_heads = 3
    fused_head_size = 4
    num_kernel_pages = num_logical_blocks * ratio
    if layout == "NHD":
        kernel_shape = (
            num_kernel_pages,
            kernel_block_size,
            num_heads,
            fused_head_size,
        )
    else:
        kernel_shape = (
            num_kernel_pages,
            num_heads,
            kernel_block_size,
            fused_head_size,
        )
    raw = (
        torch.arange(torch.tensor(kernel_shape).prod().item())
        .reshape(kernel_shape)
        .to(dtype)
    )
    spec = _AttentionSpec(
        block_size=logical_block_size,
        page_size_bytes=raw[0].numel() * raw.element_size() * ratio,
    )
    config = _CacheConfig([_CacheGroup(["attention"], spec)])
    hints = {"kv_layout": layout}
    with patch(
        "lmcache.integration.vllm.kv_cache_group_edits.get_kv_cache_spec_kind",
        return_value=KVCacheSpecKind.FULL_ATTENTION,
    ):
        edited = apply_kv_cache_group_edits(
            config,
            {"attention": raw},
            hints,  # type: ignore[arg-type]
        )["attention"]
    expected_shape = list(kernel_shape)
    expected_shape[0] = num_logical_blocks
    expected_shape[1 if layout == "NHD" else 2] = logical_block_size
    assert tuple(edited.shape) == tuple(expected_shape)
    assert edited.data_ptr() == raw.data_ptr()
    torch.testing.assert_close(edited.flatten(), raw.flatten(), rtol=0, atol=0)


def test_subpaged_fused_attention_regroups_strided_hnd_view() -> None:
    """Dense NHD pages exposed as an HND view must regroup without copying."""
    logical_block_size = 6
    physical_nhd = torch.arange(6 * 2 * 3 * 4, dtype=torch.uint8).reshape(6, 2, 3, 4)
    raw_hnd = physical_nhd.permute(0, 2, 1, 3)
    spec = _AttentionSpec(
        block_size=logical_block_size,
        page_size_bytes=logical_block_size * 3 * 4,
    )
    config = _CacheConfig([_CacheGroup(["attention"], spec)])
    hints = {"kv_layout": "HND"}
    with patch(
        "lmcache.integration.vllm.kv_cache_group_edits.get_kv_cache_spec_kind",
        return_value=KVCacheSpecKind.FULL_ATTENTION,
    ):
        edited = apply_kv_cache_group_edits(
            config,
            {"attention": raw_hnd},
            hints,  # type: ignore[arg-type]
        )["attention"]
    assert hints["kv_layout"] == "NHD"
    assert tuple(edited.shape) == (2, 3, 6, 4)
    assert edited.data_ptr() == raw_hnd.data_ptr()
    expected_nhd = physical_nhd.view(2, 6, 3, 4)
    torch.testing.assert_close(edited.permute(0, 2, 1, 3), expected_nhd, rtol=0, atol=0)


def test_subpaged_fused_attention_rejects_padded_strided_pages() -> None:
    """A non-dense page cannot be reinterpreted as adjacent logical pages."""
    storage = torch.zeros(6, 2, 3, 5, dtype=torch.uint8)
    padded = storage[..., :4].permute(0, 2, 1, 3)
    spec = _AttentionSpec(block_size=6, page_size_bytes=6 * 3 * 4)
    config = _CacheConfig([_CacheGroup(["attention"], spec)])
    with patch(
        "lmcache.integration.vllm.kv_cache_group_edits.get_kv_cache_spec_kind",
        return_value=KVCacheSpecKind.FULL_ATTENTION,
    ):
        with pytest.raises(ValueError, match="dense permutation"):
            apply_kv_cache_group_edits(
                config,
                {"attention": padded},  # type: ignore[arg-type]
                {"kv_layout": "HND"},
            )
