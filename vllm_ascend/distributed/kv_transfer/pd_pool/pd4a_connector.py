# SPDX-License-Identifier: Apache-2.0
"""Opt-in, single-request, synchronous PD handoff for the 4A experiment."""

import hashlib
import re
import struct
from dataclasses import dataclass

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)


@dataclass
class PageBatch(KVConnectorMetadata):
    jobs: list


def prompt_key(request):
    tokens = request.prompt_token_ids
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


class PD4AConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.producer = vllm_config.kv_transfer_config.kv_role == "kv_producer"
        self.conf = vllm_config
        self.layout = kv_cache_config
        self.extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.jobs = []
        self.lease = []
        self.received = set()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", self.extra.get("run", "")):
            raise ValueError("PD4A requires a unique run name")
        if vllm_config.scheduler_config.max_num_seqs != 1 or not vllm_config.model_config.enforce_eager:
            raise ValueError("PD4A requires eager mode and one active request")

    def bind_kv_cache_manager(self, kv_cache_manager):
        if not self.producer:
            from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

            self.coordinator = get_hisparse_coordinator(kv_cache_manager)

    def register_kv_caches(self, kv_caches):
        self.caches = kv_caches
        from vllm.distributed import get_tensor_model_parallel_rank

        self.rank = get_tensor_model_parallel_rank()
        if self.rank == 0:
            for gid, group in enumerate(self.layout.kv_cache_groups):
                print(
                    "PD4A GROUP",
                    gid,
                    group.manager_cls,
                    group.block_size,
                    group.host_resident,
                    len(group.kv_cache_specs),
                    list(group.kv_cache_specs)[:3],
                    flush=True,
                )
            for key in list(kv_caches)[:16]:
                v = kv_caches[key]
                print(
                    "PD4A CACHE",
                    key,
                    [
                        (tuple(t.shape), t.dtype, t.stride()) if hasattr(t, "stride") else type(t)
                        for t in (v if isinstance(v, (list, tuple)) else [v])
                    ],
                    flush=True,
                )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self.producer:
            return 0, False
        length = len(request.prompt_token_ids)
        if num_computed_tokens or length < 2:
            raise ValueError("PD4A requires a cold prefix and at least 2 tokens")
        return length - 1, bool((length - 1) % 128)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if not self.producer and not num_external_tokens:
            return
        if not self.producer:
            if num_external_tokens != len(request.prompt_token_ids) - 1:
                raise ValueError("PD4A expects the full adopted prefix")
            if num_external_tokens % 128:
                self.coordinator.keep_imported_prefix_on_host(request.request_id)
        ids = [list(x) for x in blocks.get_block_ids()]
        self.jobs.append((request.request_id, prompt_key(request), len(request.prompt_token_ids), ids))
        print("PD4A ALLOC", self.producer, request.request_id, num_external_tokens, [len(i) for i in ids], flush=True)

    def build_connector_meta(self, scheduler_output):
        batch = PageBatch(self.jobs)
        self.jobs = []
        return batch

    def _transfer(self):
        batch = self._get_connector_metadata()
        if batch.jobs:
            from .pd4a_worker import transfer

            for job in batch.jobs:
                transfer(self, *job)
                if not self.producer and (job[2] - 1) % 128:
                    self.received.add(job[0])
            batch.jobs.clear()

    def get_finished(self, finished_req_ids):
        received, self.received = self.received, set()
        return set(), received

    def start_load_kv(self, forward_context, **kwargs):
        if not self.producer:
            self._transfer()

    def wait_for_save(self):
        if self.producer:
            self._transfer()

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, *args, **kwargs):
        pass

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def shutdown(self):
        pool = getattr(self, "pool", None)
        if pool is None:
            return
        import torch

        torch.npu.synchronize()
        if self.lease:
            self.binding.reset()
            status = pool.store.batch_remove_lease(self.lease)
            print("PD4A RELEASE", self.rank, len(self.lease), status, flush=True)
            self.lease = []
        pool.close()
        del self.pool
