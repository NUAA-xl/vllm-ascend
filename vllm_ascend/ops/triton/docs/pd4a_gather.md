# PD4A page-addressed HiSparse Gather

## Description

The experimental PD4A worker binds a device address per Core Host block. A Miss copies one packed row from the leased object into the Hot buffer. All layers of the group share the table. The default HiSparse operator is unchanged.

## Parameters

| Argument | Contract |
|---|---|
| bases, layer_offset | Contiguous int64 NPU address table and byte offset of the current layer |
| source, destination | int32 row indices on device. For source row s use page s // HOST_BLOCK and row s % HOST_BLOCK |
| counts, mask_ptr, state | Compact uses per-request counts. Plan uses a Miss mask and optional request state for padding |
| hot, attention | Mutable Hot bytes and optional attention indices, with the original physical block stride |
| errors | One initially zero int32 per plan item. Codes 1, 2 and 3 report invalid destination, source or missing binding |

## Constraints

The caller owns all mappings through completion and validates byte spans before launch. Only leased, device-readable pages can be passed. Zero is reserved for an absent mapping. Page 0 is invalid. HOST_ROWS is a logical limit. Source and destination block sizes may differ. The eager worker checks errors before consumption. There is no graph mode or automatic warmup registration.

## Origin and Differences

The [standard Gather](../hisparse.py) supplies the grid, masking and destination addressing. With USE_PAGE_DVA enabled, the source comes from the block table before entering the vector loop. The layer offset is a runtime argument.

## Test Cases

Run the single-card test with pytest on an Ascend host. It covers Compact, Plan, disordered addresses, nonzero layer offset, null and unbound pages, 656/1152-byte rows, and strided destination padding.

## Example

See [the isolated NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pd4a_gather.py) and the [PD connector worker](../../../distributed/kv_transfer/pd_pool/pd4a_worker.py).
