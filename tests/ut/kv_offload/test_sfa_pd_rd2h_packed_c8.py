from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import CopySfaTailDest
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.read_thread import MembPullReadThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker import (
    BACKEND_MEMFABRIC,
    SFAPDRD2HConsumerWorker,
    SFAPDRD2HProducerWorker,
)

PACKED_C8_BYTES = get_sfa_qsfa_packed_head_dim(512, 64)


def _state():
    return SimpleNamespace(
        num_blocks=1,
        tp_size=1,
        layer_metadata={},
        main_name_to_idx={"layer": 0},
        cpu_pools=[(object(), None)],
        main_gva_bases=[(3000, 0)],
        main_block_lens=[(128 * PACKED_C8_BYTES, 0)],
        indexer_tensors=[None],
        indexer_scale_tensors=[None],
        dest_blocks_by_req={"req": (list(range(24)), [])},
        get_offload_layer_id=lambda _: 0,
        copy_sfa_tail_by_req={},
        topk_k_bases=[10000],
        topk_v_bases=[],
        topk_row_tokens=2304,
        topk_hot_tokens=2048,
        block_size=128,
        dspark_context_receiver=None,
        dspark_draft_kv_metadata={},
        dspark_draft_blocks_by_req={},
    )


def _meta(count=1):
    return {
        "layer": {
            "base_addrs": [1000] if count == 1 else [1000, 2000],
            "block_len": [128 * PACKED_C8_BYTES] if count == 1 else [128 * PACKED_C8_BYTES, 128],
            "block_size_scale": [1] if count == 1 else [1, 1],
            "main_tensor_count": count,
            "has_indexer": False,
        }
    }


def _thread():
    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread._state = _state()
    thread.tp_rank = 0
    return thread


def test_resolve_packed_c8_layer_uses_single_main_tensor():
    thread = _thread()
    layer = thread._resolve_read_layer("layer", _meta())
    assert layer["packed_c8"] is True
    assert layer["p_k_base"] == 1000
    assert layer["p_v_base"] is None
    assert layer["p_k_len"] == 128 * PACKED_C8_BYTES
    assert layer["p_v_len"] == 0
    with pytest.raises(RuntimeError, match="one packed-C8 tensor"):
        thread._resolve_read_layer("layer", _meta(count=2))


def test_packed_c8_debug_counts_one_main_descriptor():
    thread = _thread()
    layer = thread._resolve_read_layer("layer", _meta())
    _, _, lengths, info = thread._build_req_descriptors(layer, "req", [0], [], True)
    assert lengths == [128 * PACKED_C8_BYTES]
    assert info is not None
    assert info["n_main"] == 1
    assert info["atomic_transfers"] == 1


def test_packed_c8_dense_descriptors_do_not_include_v_plane():
    thread = _thread()
    thread._state.copy_sfa_tail_by_req["req"] = CopySfaTailDest(
        pool_slot=0,
        tail_tokens=0,
        tail_block_index=0,
        dense=True,
        kv_tokens=300,
    )
    layer = thread._resolve_read_layer("layer", _meta())
    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req",
        [0, 1, 2],
        [],
        False,
    )
    assert peer == [1000, 1000]
    assert local == [3000, 10000]
    assert lengths == [3 * 128 * PACKED_C8_BYTES, 300 * PACKED_C8_BYTES]


def test_packed_c8_tail_descriptor_uses_circular_tail_without_v_plane():
    thread = _thread()
    thread._state.copy_sfa_tail_by_req["req"] = CopySfaTailDest(
        pool_slot=0,
        tail_tokens=69,
        tail_block_index=23,
        dense=False,
        kv_tokens=3013,
    )
    layer = thread._resolve_read_layer("layer", _meta())
    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req",
        list(range(24)),
        [],
        False,
    )
    assert peer[-1] == 1000 + 23 * 128 * PACKED_C8_BYTES
    assert local[-1] == 10000 + (2048 + 128) * PACKED_C8_BYTES
    assert lengths[-1] == 69 * PACKED_C8_BYTES


def test_consumer_binds_packed_hot_bases_without_v():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker.offload_manager = SimpleNamespace(
        use_fused_copy_sfa=True,
        topk_buffers_k=[torch.zeros(1, 2304, 1, PACKED_C8_BYTES, dtype=torch.int8)],
        topk_buffers_v=[None],
        block_size=128,
    )
    worker._bind_copy_sfa_tail_destinations()
    assert worker._topk_k_bases
    assert worker._topk_v_bases == []
    assert worker._topk_row_tokens == 2304
    assert worker._topk_hot_tokens == 2048


def test_consumer_registers_host_and_hot_destinations():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    indexer = torch.zeros(2, 128, 1, 128, dtype=torch.int8)
    host = torch.zeros(3, 128, 1, PACKED_C8_BYTES, dtype=torch.int8)
    hot = torch.zeros(4, 2304, 1, PACKED_C8_BYTES, dtype=torch.int8)
    worker.offload_manager = SimpleNamespace(
        k_caches_cpu=[host],
        v_caches_cpu=[None],
        topk_buffers_k=[hot],
        topk_buffers_v=[None],
    )
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.global_memfabric_te") as engine:
        worker._register_memfabric_destinations({"indexer": (indexer,)})
    engine.register_buffer.assert_called_once()
    ptrs, lengths = engine.register_buffer.call_args.args
    sizes = dict(zip(ptrs, lengths))
    assert sizes == {
        indexer.data_ptr(): indexer.numel(),
        host.data_ptr(): host.numel(),
        hot.data_ptr(): hot.numel(),
    }


def test_consumer_registration_merges_shared_bf16_topk_storage():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    k_bytes = 256 * 512 * torch.bfloat16.itemsize
    v_bytes = 256 * 64 * torch.bfloat16.itemsize
    raw = torch.zeros(k_bytes + v_bytes, dtype=torch.int8)
    topk_k = raw[:k_bytes].view(torch.bfloat16).view(1, 256, 1, 512)
    topk_v = raw[k_bytes:].view(torch.bfloat16).view(1, 256, 1, 64)
    worker.offload_manager = SimpleNamespace(
        k_caches_cpu=[],
        v_caches_cpu=[],
        topk_buffers_k=[topk_k],
        topk_buffers_v=[topk_v],
    )

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.global_memfabric_te") as engine:
        worker._register_memfabric_destinations({"layer": (topk_k, topk_v)})

    engine.register_buffer.assert_called_once_with([raw.data_ptr()], [raw.numel()])


def test_consumer_main_count_excludes_indexer_and_scale():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    main_name = "model.layers.0.self_attn.attn"
    indexer_name = "model.layers.0.self_attn.attn.indexer"
    host = torch.zeros(1, 128, 1, PACKED_C8_BYTES, dtype=torch.int8)
    indexer = torch.zeros(1, 128, 1, 128, dtype=torch.int8)
    scale = torch.zeros(1, 128, 1, dtype=torch.float32)
    worker.offload_manager = SimpleNamespace(
        offload_layer_names=[main_name],
        k_caches_cpu=[host],
        v_caches_cpu=[None],
        gvas_k_bases=[host.data_ptr()],
        gvas_v_bases=[0],
        cpu_block_lens=[(128 * PACKED_C8_BYTES, 0)],
    )
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=1,
        kv_cache_groups=[SimpleNamespace(layer_names=[main_name]), SimpleNamespace(layer_names=[indexer_name])],
    )
    worker.tp_rank = 0
    worker.dspark_draft_layer_names = ()
    worker.dspark_draft_kv_metadata = {}
    worker.layer_metadata = {}
    worker.engine = object()
    worker.side_channel_port = 0
    worker._ensure_engine = MagicMock()
    worker._register_memfabric_destinations = MagicMock()
    worker._bind_copy_sfa_tail_destinations = MagicMock()
    worker._build_consumer_read_state = MagicMock(return_value=object())

    class FakeReadThread:
        def __init__(self, *args, **kwargs):
            self.ready_event = MagicMock()
            self.ready_event.wait.return_value = True
            self.startup_error = None

        def start(self):
            return None

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.MembPullReadThread", FakeReadThread):
        worker._register_memfabric_pull({main_name: (host, None), indexer_name: (indexer, scale)})

    metadata = worker.layer_metadata[main_name]
    assert metadata.main_tensor_count == 1
    assert metadata.kv_caches_base_addr == [host.data_ptr(), indexer.data_ptr(), scale.data_ptr()]
    assert metadata.tensor_group_idx == [0, 1, 1]


@pytest.mark.parametrize("spec_c8", [True, False])
@pytest.mark.parametrize("packed_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("qk_rope_head_dim", [64, 0])
def test_producer_filters_none_and_publishes_single_main_tensor(spec_c8, packed_dtype, qk_rope_head_dim):
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    group = SimpleNamespace(
        kv_cache_spec=SimpleNamespace(cache_sparse_sfa_c8=spec_c8),
        layer_names=["model.layers.0.self_attn.attn"],
    )
    worker._backend = BACKEND_MEMFABRIC
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=qk_rope_head_dim)
        )
    )
    worker.kv_cache_config = SimpleNamespace(num_blocks=1, kv_cache_groups=[group])
    worker.kv_cache_specs = [group.kv_cache_spec]
    worker.layer_metadata = {}
    worker.dspark_draft_layer_names = ()
    worker.dspark_draft_kv_metadata = {}
    worker.last_layer_idx = 0
    worker.total_layers = 1
    worker.stage_layer_names = []
    worker._build_producer_send_state = MagicMock(return_value=object())
    packed_dim = get_sfa_qsfa_packed_head_dim(512, qk_rope_head_dim)
    packed = torch.zeros(1, 128, 1, packed_dim, dtype=packed_dtype)

    class FakeSendThread:
        def __init__(self, ready_event, state, device_id):
            ready_event.set()

        startup_error = None

        def start(self):
            return None

        def stop(self):
            return None

    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.collect_storage_merged_register_regions",
            return_value=SimpleNamespace(ptrs=[], lengths=[]),
        ),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.validate_register_region_count"),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.global_memfabric_te") as engine,
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.MembPullSendingThread", FakeSendThread),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker.torch.npu.current_device", return_value=0),
    ):
        worker.register_kv_caches({"model.layers.0.self_attn.attn": (packed, None)})

    engine.register_buffer.assert_called_once_with([], [])
    metadata = worker.layer_metadata["model.layers.0.self_attn.attn"]
    assert metadata.main_tensor_count == 1
    assert len(metadata.kv_caches_base_addr) == 1
    assert metadata.block_len == [128 * packed_dim]
