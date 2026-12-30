# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise both page-table paths without external services."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.pd4a_gather import gather_rows_kernel


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("width", [656, 1152])
def test_pd4a_page_bounds_and_scattered_rows(compact, width):
    # Distinct Host and Hot geometries, with a gap between Hot pages.
    block, hot_block, k = 128, 16, 17
    fixture = torch.randint(
        0, 256, (2, 2, block, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(123)
    )
    owner = fixture.npu()
    bases = torch.tensor([0, owner[1].data_ptr(), 0, owner[0].data_ptr()], dtype=torch.int64, device="npu")
    src = torch.tensor([[128, 511, 0, 256, 512] + [-1] * 12], dtype=torch.int32, device="npu")
    dst = torch.tensor([[1, 16, 2, 3, 4] + [0] * 12], dtype=torch.int32, device="npu")
    mask = torch.tensor([[1] * 5 + [0] * 12], dtype=torch.int32, device="npu")
    counts = torch.tensor([5], dtype=torch.int32, device="npu")
    errors = torch.zeros_like(src)
    stride = hot_block * width + 32
    hot = torch.full((2, stride), 77, dtype=torch.uint8, device="npu")
    gather_rows_kernel[(k, 1) if compact else (1, k)](
        0,
        hot,
        src,
        dst,
        counts,
        mask,
        src,
        src,
        bases,
        errors,
        block * width,
        USE_PAGE_DVA=True,
        HOST_BLOCK=block,
        HOST_ROWS=4 * block,
        HOT_ROWS=32,
        ROW_BYTES=width,
        HOT_BLOCK=hot_block,
        HOT_STRIDE_BYTES=stride,
        TOP_K=k,
        ATTENTION_BLOCK=0,
        HAS_ATTENTION=False,
        HAS_STATE=False,
        BLOCK=1024,
        PARALLEL_COLUMNS=k if compact else 0,
        multibuffer=False,
    )
    expected = torch.full_like(hot, 77, device="cpu")
    expected[0, width : 2 * width] = fixture[1, 1, 0]
    expected[1, :width] = fixture[0, 1, -1]
    assert torch.equal(hot.cpu(), expected)
    assert errors.cpu().tolist() == [[0, 0, 2, 3, 2] + [0] * 12]
