# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project. 4A experiment based on 9a1096287.
from vllm.triton_utils import tl, triton

_INVALID_INDEX = tl.constexpr(-1)


@triton.jit
def _copy_page_row(
    bases,
    hot,
    errors,
    index,
    src,
    dst,
    layer_offset,
    hot_rows,
    HOST_BLOCK: tl.constexpr,
    HOST_ROWS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
    HOT_STRIDE_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A separate error slot per active item avoids contended atomics.
    if (dst < 0) | (dst >= hot_rows):
        tl.store(errors + index, 1)
    elif (src < HOST_BLOCK) | (src >= HOST_ROWS):
        tl.store(errors + index, 2)
    else:
        page = src // HOST_BLOCK
        t = src % HOST_BLOCK
        base = tl.load(bases + page)
        if base == 0:
            tl.store(errors + index, 3)
        else:
            addr = base.to(tl.uint64) + layer_offset.to(tl.uint64) + t.to(tl.uint64) * ROW_BYTES
            ptr = addr.to(tl.pointer_type(tl.uint8))
            dst_off = dst.to(tl.int64) // HOT_BLOCK * HOT_STRIDE_BYTES + dst % HOT_BLOCK * ROW_BYTES
            lane = tl.arange(0, BLOCK)
            for start in range(0, ROW_BYTES, BLOCK):
                active = start + lane < ROW_BYTES
                data = tl.load(ptr + start + lane, mask=active, other=0)
                tl.store(hot + dst_off + start + lane, data, mask=active)


@triton.jit(do_not_specialize=["prefill_hot_rows", "prefill_plan_width", "layer_offset"])
def gather_rows_kernel(
    host_address,
    hot,
    source,
    destination,
    counts,
    mask_ptr,
    attention,
    state,
    bases,
    errors,
    layer_offset,
    USE_PAGE_DVA: tl.constexpr,
    HOST_BLOCK: tl.constexpr,
    HOST_ROWS: tl.constexpr,
    HOT_ROWS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
    HOT_STRIDE_BYTES: tl.constexpr,
    TOP_K: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    HAS_ATTENTION: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BLOCK: tl.constexpr,
    PARALLEL_COLUMNS: tl.constexpr = 0,
    prefill_hot_rows=None,
    prefill_plan_width=None,
):
    row = tl.program_id(1) if PARALLEL_COLUMNS > 0 else tl.program_id(0)
    offset = tl.arange(0, BLOCK)
    padding = tl.load(state + row) < 0 if HAS_STATE else False
    if PARALLEL_COLUMNS > 0:
        tl.static_assert(not HAS_ATTENTION)
        count = tl.minimum(TOP_K, tl.maximum(tl.load(counts + row), 0))
        # Empty compact plans do not inspect stale source/destination entries.
        # Keep enough independent programs for small misses and retain the
        # original contiguous byte-copy shape instead of a wide 2-D payload.
        if ~padding:
            for col in range(tl.program_id(0), count, PARALLEL_COLUMNS):
                index = row * TOP_K + col
                src = tl.load(source + index)
                dst = tl.load(destination + index)
                valid = (src >= 0) & (dst >= 0) & (dst < HOT_ROWS)
                if USE_PAGE_DVA:
                    _copy_page_row(
                        bases,
                        hot,
                        errors,
                        index,
                        src,
                        dst,
                        layer_offset,
                        HOT_ROWS,
                        HOST_BLOCK,
                        HOST_ROWS,
                        ROW_BYTES,
                        HOT_BLOCK,
                        HOT_STRIDE_BYTES,
                        BLOCK,
                    )
                elif valid:
                    host = host_address.to(tl.pointer_type(tl.uint8))
                    destination_offset = dst.to(tl.int64) // HOT_BLOCK * HOT_STRIDE_BYTES + dst % HOT_BLOCK * ROW_BYTES
                    for start in range(0, ROW_BYTES, BLOCK):
                        payload = tl.load(
                            host + src.to(tl.int64) * ROW_BYTES + start + offset,
                            mask=(src < HOST_ROWS) & (start + offset < ROW_BYTES),
                            other=0,
                        )
                        tl.store(hot + destination_offset + start + offset, payload, mask=start + offset < ROW_BYTES)
    else:
        plan_width = TOP_K if prefill_plan_width is None else prefill_plan_width
        hot_rows = HOT_ROWS if prefill_hot_rows is None else prefill_hot_rows
        col = tl.program_id(1)
        index = row * plan_width + col
        dst = tl.load(destination + index)
        if HAS_ATTENTION:
            value = tl.where(
                (dst >= 0) & ~padding, dst // HOT_BLOCK * ATTENTION_BLOCK + dst % HOT_BLOCK, _INVALID_INDEX
            )
            tl.store(attention + index, value)
        copy = tl.load(mask_ptr + index) != 0
        if copy & ~padding:
            src = tl.load(source + index)
            valid = (src >= 0) & (dst >= 0) & (dst < hot_rows)
            if USE_PAGE_DVA:
                _copy_page_row(
                    bases,
                    hot,
                    errors,
                    index,
                    src,
                    dst,
                    layer_offset,
                    hot_rows,
                    HOST_BLOCK,
                    HOST_ROWS,
                    ROW_BYTES,
                    HOT_BLOCK,
                    HOT_STRIDE_BYTES,
                    BLOCK,
                )
            elif valid:
                host = host_address.to(tl.pointer_type(tl.uint8))
                destination_offset = dst.to(tl.int64) // HOT_BLOCK * HOT_STRIDE_BYTES + dst % HOT_BLOCK * ROW_BYTES
                for start in range(0, ROW_BYTES, BLOCK):
                    payload = tl.load(
                        host + src.to(tl.int64) * ROW_BYTES + start + offset,
                        mask=(src < HOST_ROWS) & (start + offset < ROW_BYTES),
                        other=0,
                    )
                    tl.store(hot + destination_offset + start + offset, payload, mask=start + offset < ROW_BYTES)
