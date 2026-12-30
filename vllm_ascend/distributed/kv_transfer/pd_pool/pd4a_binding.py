# SPDX-License-Identifier: Apache-2.0
"""Address-only Host backing for the synchronous PD4A smoke test."""

import ctypes
from pathlib import Path

import numpy as np
import torch
from vllm.v1.hisparse.host_pool_provider import HostKVBinding


def device_address(gva, size):
    import memfabric_hybrid as mf

    lib = ctypes.CDLL(str(Path(mf.__file__).parent / "lib/libmf_hybm_core.so"))
    convert = lib.hybm_gva_to_va
    convert.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
    convert.restype = ctypes.c_int32

    def dva(g):
        out = ctypes.c_uint64()
        if convert(g, 1, ctypes.byref(out)) or not 0 < out.value < 2**63:
            raise RuntimeError("No device mapping for PD4A page")
        return out.value

    if not 0 < gva < 2**64 - size:
        raise ValueError("Invalid GVA")
    start = dva(gva)
    if dva(gva + size - 1) != start + size - 1:
        raise ValueError("Invalid PD4A mapped span")
    return start


class PD4ABinding(HostKVBinding):
    """Logical Host IDs index the DVA table. SDK DMA descriptors use GVA."""

    def __init__(self, config, logical_size):
        (gid,) = config.host_group_ids
        group = config.kv_cache_groups[gid]
        self.block_size = group.block_size
        self.capacity = config.hisparse_host_num_blocks
        self.row_bytes = 656
        self.pool = None
        self.private_keys = []
        if self.block_size != 128 or not self.capacity:
            raise ValueError("Expected 128-row C8 Host pages")
        self.table = None
        self.gvas = np.zeros(self.capacity, dtype=np.uint64)
        self.private = set()
        self.written = 0
        print("PD4A ADDRESS ONLY", self.capacity, logical_size, "tensor_bytes=0", flush=True)

    def reset(self):
        torch.npu.synchronize()
        if self.private_keys:
            # Abort unpublished private tails. They never enter prefix lookup.
            status = self.pool.store.batch_write_finish(self.private_keys, [-1] * len(self.private_keys))
            print("PD4A RETIRE", self.written, status, flush=True)
            if status is None or len(status) != len(self.private_keys) or any(status):
                raise RuntimeError(f"Cannot retire private pages {status}")
        self.private_keys = []
        self.private.clear()
        self.table = None
        self.gvas.fill(0)
        self.written = 0

    def install(self, table, pool, infos, private, prefix):
        if self.table is not None or len(private) != 1 or not 0 < private[0] < self.capacity:
            raise ValueError("Expected one fresh private D page")
        table.validate_write(private)
        for h, info in zip(table.host_ids, infos, strict=True):
            self.gvas[h] = info.gva_list()[0]
        self.table = table
        self.pool = pool
        self.prefix = prefix
        self._allocate(private[0])

    def _allocate(self, h):
        from memcache_hybrid import ReplicateConfig

        table, pool = self.table, self.pool
        if not 0 < h < self.capacity or h in table.host_ids or self.gvas[h]:
            raise ValueError("Bad private grant")
        cfg = ReplicateConfig()
        cfg.replicaNum = 1
        cfg.preferredLocalServiceIDs = [pool.owner_rank]
        size = len(table.offsets) * table.block_size * table.row_bytes
        keys = [f"{self.prefix}-private-r{pool.owner_rank}-h{h}"]
        (gva,) = pool.store.batch_alloc(keys, [size], media=1, leaseTtlMs=600000, replicateConfig=cfg)
        if not 0 < gva < (1 << 64) - size:
            raise RuntimeError("No private MemCache page")
        self.private_keys.extend(keys)
        self.private.add(h)
        self.gvas[h] = gva
        table.base_by_h[h] = device_address(gva, size)
        # Core can restore a whole page even when only its prefix has been written.
        blank = torch.zeros(size, dtype=torch.uint8, device="npu")
        torch.npu.current_stream().synchronize()
        if pool.store.batch_copy([gva], [blank.data_ptr()], [size], direct=0):
            raise RuntimeError("Cannot initialize PD4A private page")
        print("PD4A PRIVATE", pool.rank, h, size, "table_bytes", self.capacity * 8, flush=True)

    def validate_write(self, block_ids):
        if self.table is None:
            raise RuntimeError("PD4A missing active session")
        ids = set(map(int, block_ids.flat))
        self.table.validate_write(ids)
        for h in ids - self.private:
            # A single-flight worker can cross a page boundary during decode.
            # Only a Core-issued mirror write can create a fresh private page.
            if not self.private:
                raise RuntimeError("PD4A missing initial private page")
            self._allocate(h)

    def resolve_rows(self, layer_name, rows, counts):
        if self.table is None or np.any(rows < 0) or np.any(rows >= self.capacity * self.block_size):
            raise RuntimeError("Missing PD4A binding")
        ids, offsets = np.divmod(rows, self.block_size)
        base = self.gvas[ids]
        if np.any(base == 0):
            raise RuntimeError("PD4A row refers to an unbound page")
        return base + np.uint64(self.table.offsets[layer_name]) + offsets.astype(np.uint64) * self.row_bytes

    def transfer(self, src, dst, sizes, *, to_host):
        if not len(src):
            return
        # The SDK call is synchronous. Drain the producer event on the DMA stream first.
        torch.npu.current_stream().synchronize()
        if not to_host:
            # The private page is still ALLOCATED, not published for a keyed
            # read. Restore through the owning worker's live device mapping.
            stream = torch.npu.current_stream()
            addresses = [device_address(int(g), int(n)) for g, n in zip(src.tolist(), sizes.tolist(), strict=True)]
            ptrs = torch.tensor(addresses, dtype=torch.int64, device="npu")
            targets = dst.to(device="npu", dtype=torch.int64)
            lengths = sizes.to(device="npu", dtype=torch.int32)
            count = torch.tensor([len(addresses)], dtype=torch.int32, device="npu")
            result = self.pool.store.sparse_copy(
                ptrs.data_ptr(), targets.data_ptr(), lengths.data_ptr(), count.data_ptr(), int(stream.npu_stream)
            )
            stream.synchronize()
            if result not in (None, 0):
                raise RuntimeError(f"Private page restore failed {result}")
            if self.pool.rank == 0:
                print("PD4A RESTORE", len(addresses), sum(sizes.tolist()), flush=True)
            return
        gva, hbm = (dst, src) if to_host else (src, dst)
        rc = self.pool.store.batch_copy(
            gva.numpy().view(np.uint64).tolist(),
            hbm.numpy().view(np.uint64).tolist(),
            sizes.tolist(),
            direct=0 if to_host else 1,
        )
        if rc != 0:
            raise RuntimeError(f"PD4A private row DMA failed {rc}")
        if to_host:
            if not self.written and self.pool.rank == 0:
                print("PD4A PRIVATE WRITE", len(src), sum(sizes.tolist()), flush=True)
            self.written += sum(sizes.tolist())
