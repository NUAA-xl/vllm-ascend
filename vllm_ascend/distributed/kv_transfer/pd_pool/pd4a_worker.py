# SPDX-License-Identifier: Apache-2.0
"""Synchronous, single-flight PD transport for replicated MLA keys on A3.

The producer publishes the common C8 payload from TP0 only. The decoder
imports each complete page as a direct Host source, and restores the small
indexer component into its normal device pages. No raw pointer crosses RPC.
"""

import json
from pathlib import Path

import torch
from vllm.v1.hisparse.imported_pages import ImportedPages

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps, _cache_layout
from vllm_ascend.ops.triton.pd4a_gather import gather_rows_kernel

from .pd4a_binding import PD4ABinding, device_address

B, R = 128, 656
S = B * R


def _ok(status):
    if status != 0:
        raise RuntimeError(f"PD4A MemCache returned {status}")


class _Pool(MemcacheBackend):
    def __init__(self, connector):
        self.producer = connector.producer
        self.rank = connector.rank
        self.tp = connector.conf.parallel_config.tensor_parallel_size
        self.extra = connector.extra
        super().__init__(connector.conf.parallel_config)

    def _setup_store(self):
        from memcache_hybrid import DistributedObjectStore, LocalConfig

        config = LocalConfig()
        config.meta_service_url = self.extra["meta_service_url"]
        config.config_store_url = self.extra["config_store_url"]
        config.world_size = self.tp + 1
        config.protocol = "device_sdma"
        config.enable_56bits_gva = False
        config.dram_map_host_va = True
        config.dram_size = config.max_dram_size = "1GB"
        config.hbm_size = config.max_hbm_size = "0"
        config.deployment_mode = "in_process"
        config.log_output_target = "both"
        config.log_level = "warn"
        config.log_path = "/tmp"
        config.role = "writer" if self.producer else "memory"
        config.backend_id = f"e2e-{config.role}-{self.rank}"
        store = DistributedObjectStore()
        _ok(store.setup(config))
        _ok(store.init(self.device_id, init_bm=True))
        self.owner_rank = store.get_local_service_id()
        print("PD4A BM ready", self.rank, self.owner_rank, flush=True)
        return store


def _device_pages(infos, owner, expected_bytes):
    addresses = []
    for info in infos:
        if info.loc_list()[0] != owner or info.size() != expected_bytes:
            raise RuntimeError(
                f"Bad PD placement or size {info.loc_list()}, {info.size()}, expected {owner}, {expected_bytes}"
            )
        gva = info.gva_list()[0]
        addresses.append(device_address(gva, expected_bytes))
    return addresses


def _objects(connector):
    main, index = {}, {}
    for gid in connector.layout.transfer_group_ids:
        group = connector.layout.kv_cache_groups[gid]
        for name, spec in group.kv_cache_specs.items():
            if group.host_resident and not connector.producer:
                main[name] = (gid, ())
                continue
            obj = connector.caches[name]
            parts = tuple(obj) if isinstance(obj, (tuple, list)) else (obj,)
            if not all(isinstance(t, torch.Tensor) for t in parts):
                raise ValueError(f"Unknown tensor for {name}")
            size = sum(t[0].numel() * t.element_size() for t in parts)
            if "indexer" in name or "Indexer" in type(spec).__name__:
                index[name] = (gid, parts)
            elif size == S:
                main[name] = (gid, parts)
            else:
                raise RuntimeError(
                    f"Unrecognized KV: {gid} {name} {type(spec)} {size} {[(t.shape, t.dtype) for t in parts]}"
                )
    if not main or not index:
        raise RuntimeError(f"PD4A layout missing {len(main)=} {len(index)=}")
    return dict(sorted(main.items())), dict(sorted(index.items()))


def _chunks(layers, ids, i, valid=B):
    for name, (gid, parts) in layers.items():
        h = ids[gid][i]
        if h <= 0:
            raise RuntimeError(f"Null block for {name}")
        for t in parts:
            part = t[h]
            if not part.is_contiguous():
                raise ValueError(f"Strided component {name} {part.shape} {part.stride()}")
            if part.numel() % B:
                raise ValueError(f"Cannot split {name} into token rows")
            yield part.view(-1)[: valid * (part.numel() // B)]


def _put(pool, keys, layers, ids, *, first=0, last_count=B):
    from memcache_hybrid import ReplicateConfig

    cfg = ReplicateConfig()
    cfg.replicaNum = 1
    cfg.preferredLocalServiceIDs = [pool.owner_rank]
    if not keys:
        return 0
    parts = [list(_chunks(layers, ids, first + i, last_count if i + 1 == len(keys) else B)) for i in range(len(keys))]
    sizes = [sum(x.numel() * x.element_size() for x in page) for page in parts]
    gvas = pool.store.batch_alloc(keys, sizes, media=1, replicateConfig=cfg)
    if len(gvas) != len(keys) or not all(0 < a < 2**64 - 1 for a in gvas):
        raise RuntimeError("Incomplete MemCache allocation")
    src, dst, lengths = [], [], []
    for page, start in zip(parts, gvas):
        for x in page:
            length = x.numel() * x.element_size()
            src.append(x.data_ptr())
            dst.append(start)
            lengths.append(length)
            start += length
    torch.npu.synchronize()
    _ok(pool.store.batch_copy(dst, src, lengths, direct=0))
    torch.npu.synchronize()
    if list(pool.store.batch_write_finish(keys, [0] * len(keys))) != [0] * len(keys):
        raise RuntimeError("Could not publish all KV objects")
    return sum(sizes)


def _restore_indexer(pool, keys, layers, ids, last_count):
    parts = [list(_chunks(layers, ids, i, last_count if i + 1 == len(keys) else B)) for i in range(len(keys))]
    sizes = [[x.numel() * x.element_size() for x in page] for page in parts]
    addrs = [[x.data_ptr() for x in page] for page in parts]
    results = pool.get(keys, addrs, sizes)
    if results is None or len(results) != len(keys) or any(results):
        raise RuntimeError(f"Indexer GET failed {results}")
    torch.npu.synchronize()
    return sum(map(sum, sizes))


def _restore_tail(c, key, owner, count, layers, h):
    # P stores count+1 valid rows per layer. D will recompute the last row.
    # Stage only the inherited tail, never copy complete borrowed pages.
    (info,) = c.pool.batch_get_key_info([key])
    stride = (count + 1) * R
    if info.loc_list()[0] != owner or info.size() != layers * stride:
        raise ValueError("Tail layout does not match P")
    src = info.gva_list()[0]
    dst = int(c.binding.gvas[h])
    width = count * R
    tmp = torch.empty((layers, width), dtype=torch.uint8, device="npu")
    host_in = [src + i * stride for i in range(layers)]
    host_out = [dst + i * S for i in range(layers)]
    buf = [tmp.data_ptr() + i * width for i in range(layers)]
    torch.npu.synchronize()
    _ok(c.pool.store.batch_copy(host_in, buf, [width] * layers, direct=1))
    torch.npu.synchronize()
    _ok(c.pool.store.batch_copy(host_out, buf, [width] * layers, direct=0))
    torch.npu.synchronize()
    print("PD4A TAIL", c.rank, "inherited", count, "source_rows", count + 1, "bytes", width * layers, flush=True)


class _DirectOps(HiSparseNPUOps):
    """Per-layer wrapper with an unchanged Core logical row and device slot ABI."""

    def _gather(self, host_cache, hot_cache, source, destination, counts, mask, state, attention, attention_block):
        width, hot_block, hot_rows, hot_stride = _cache_layout(host_cache, hot_cache)
        rows, topk = source.shape
        pages = self.imported
        if width != pages.row_bytes or rows == 0 or topk == 0:
            raise RuntimeError(f"Invalid 4A layout {width=} {rows=} {topk=}")
        cols = min(topk, 128) if counts is not None else 0
        prefill = not cols and state is None and attention is None
        errors = torch.zeros_like(source)
        gather_rows_kernel[(cols, rows) if cols else (rows, topk)](
            0,
            hot_cache.view(torch.uint8),
            source,
            destination,
            counts if cols else source,
            mask if mask is not None else source,
            attention if attention is not None else source,
            state if state is not None else source,
            self.base_table,
            errors,
            self.offset,
            USE_PAGE_DVA=True,
            HOST_BLOCK=B,
            HOST_ROWS=pages.base_by_h.numel() * B,
            HOT_ROWS=0 if prefill else hot_rows,
            ROW_BYTES=width,
            HOT_BLOCK=hot_block,
            HOT_STRIDE_BYTES=hot_stride,
            TOP_K=0 if prefill else topk,
            ATTENTION_BLOCK=attention_block,
            HAS_ATTENTION=attention is not None,
            HAS_STATE=state is not None,
            BLOCK=1024,
            PARALLEL_COLUMNS=cols,
            prefill_hot_rows=hot_rows if prefill else None,
            prefill_plan_width=topk if prefill else None,
            multibuffer=False,
        )
        # Eager correctness probe: fail before the attention output becomes visible.
        error = errors.cpu()
        if error.any():
            bad = error.nonzero()[0].tolist()
            raise RuntimeError(
                f"PD4A invalid Miss {self.layer} {bad} src={source.cpu()[tuple(bad)]} code={error[tuple(bad)]}"
            )
        if self.debug:
            valid = (torch.arange(topk)[None, :] < counts.cpu()[:, None]) if cols else (mask.cpu() != 0)
            if state is not None:
                valid &= (state.cpu() >= 0)[:, None]
            src = source.cpu()[valid].tolist()
            remote = sum((int(x) // B) in pages.host_ids for x in src)
            print(
                "PD4A GATHER",
                self.layer,
                "compact" if cols else "plan",
                len(src),
                "remote",
                remote,
                "sample",
                src[:5],
                flush=True,
            )


def _bind(connector, layers, table, private, infos, prefix):
    context = connector.conf.compilation_config.static_forward_context
    binding = context[next(iter(layers))].hisparse_cache.runtime.host_pool.binding
    if not isinstance(binding, PD4ABinding):
        raise ValueError("Expected address-only Host pool")
    connector.binding = binding
    binding.install(table, connector.pool, infos, private, prefix)
    for i, name in enumerate(layers):
        runtime = context[name].hisparse_cache.runtime
        ops = runtime.cache_ops
        if not isinstance(ops, HiSparseNPUOps) or ops.urma_group is not None or runtime.rows_per_unit != 1:
            raise RuntimeError(f"Unsupported HiSparse mode {name}")
        bound = _DirectOps(ops.host_mapping)
        bound.__dict__.update(vars(ops))
        bound.layer, bound.offset = name, table.offsets[name]
        bound.imported = table
        bound.base_table = table.base_by_h
        if runtime.host_pool.binding is not binding or runtime.residency_host_cache is not None:
            raise RuntimeError("Unexpected secondary Host pool")
        bound.debug = connector.rank == 0 and name in (
            "model.layers.0.self_attn.attn",
            "model.layers.77.self_attn.attn",
        )
        runtime.cache_ops = bound
    torch.npu.synchronize()


def transfer(c, req_id, digest, length, ids):
    if c.producer and c.rank != 0:
        return
    pages, tail = divmod(length - 1, B)
    folder = Path("/exp") / c.extra["run"]
    prefix = folder.name + "-" + digest
    main, index = _objects(c)
    if c.rank == 0:
        print("PD4A LAYOUT", len(main), len(index), list(main)[:2], list(index)[:2], flush=True)
    if not hasattr(c, "pool"):
        c.pool = _Pool(c)
    pool = c.pool
    main_keys = [f"{prefix}-m{i}" for i in range(pages)]
    tail_keys = [f"{prefix}-t{tail + 1}"] if tail else []
    index_keys = [f"{prefix}-i{i}" for i in range(pages + bool(tail))]
    manifest = folder / (prefix + ".manifest")
    if c.producer:
        data = _put(pool, main_keys, main, ids)
        _put(pool, tail_keys, main, ids, first=pages, last_count=tail + 1)
        idx = _put(pool, index_keys, index, ids, last_count=tail or B)
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"main": list(main), "index": list(index), "owner": pool.owner_rank}))
        tmp.replace(manifest)
        print("PD4A PUBLISHED", digest, data, idx, pages, flush=True)
        return
    info = json.loads(manifest.read_text())
    if list(main) != info["main"] or list(index) != info["index"]:
        raise RuntimeError("Layer mismatch between producer and consumer")
    if getattr(c, "lease", None):
        torch.npu.synchronize()
        c.binding.reset()
        _ok(pool.store.batch_remove_lease(c.lease))
        c.lease = []
    keys = main_keys + index_keys + tail_keys
    grants = pool.batch_add_lease(keys, 600000)
    held = [k for k, s in zip(keys, grants) if s == 0]
    try:
        if len(held) != len(keys):
            raise RuntimeError(f"Lease failure {grants}")
        infos = pool.batch_get_key_info(main_keys) if main_keys else []
        addresses = _device_pages(infos, info["owner"], len(main) * S)
        (gid,) = {g for g, _ in main.values()}
        host_ids = ids[gid][:pages]
        capacity = c.layout.hisparse_host_num_blocks
        table = ImportedPages.bind(
            "npu", B, R, capacity, list(main), main_keys, host_ids, addresses, [x.size() for x in infos], pool
        )
        idx_bytes = _restore_indexer(pool, index_keys, index, ids, tail or B)
        private = ids[gid][pages:]
        table.validate_write(private)
        _bind(c, main, table, private, infos, prefix)
        if tail:
            _restore_tail(c, tail_keys[0], info["owner"], tail, len(main), private[0])
        print(
            "PD4A IMPORTED",
            c.rank,
            req_id,
            info["owner"],
            host_ids,
            private,
            "main_get_bytes=0",
            "index_bytes",
            idx_bytes,
            flush=True,
        )
        c.lease = held
    except BaseException:
        torch.npu.synchronize()
        if hasattr(c, "binding"):
            c.binding.reset()
        if held:
            pool.store.batch_remove_lease(held)
        raise
