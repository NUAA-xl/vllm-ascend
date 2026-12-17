"""Unit tests for the isolated MemFabric transfer-engine singleton."""

import sys
from enum import Enum
from types import ModuleType
from unittest.mock import MagicMock, call, patch

import pytest

pytest.importorskip("vllm")

from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (  # noqa: E402
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
    GlobalMemfabricTE,
    _merge_urma_registration_ranges,
)


class _FakeTransDataOpType(Enum):
    SDMA = 1
    DEVICE_RDMA = 2
    DEVICE_URMA = 3


def _fake_memfabric(raw_engine: MagicMock) -> ModuleType:
    module = ModuleType("memfabric_hybrid")
    module.TransferEngine = MagicMock(return_value=raw_engine)  # type: ignore[attr-defined]
    module.set_conf_store_tls = MagicMock()  # type: ignore[attr-defined]
    module.set_log_level = MagicMock()  # type: ignore[attr-defined]
    module.TransDataOpType = _FakeTransDataOpType  # type: ignore[attr-defined]
    return module


def test_memfabric_initialization_publishes_session_from_engine_port():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    module = _fake_memfabric(raw_engine)
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=3)

    with patch.dict(sys.modules, {"memfabric_hybrid": module}):
        engine = manager.get_transfer_engine("192.168.1.10")

    assert manager.unique_id == "192.168.1.10:23456"
    assert engine.get_rpc_port() == 23456
    module.set_log_level.assert_called_once_with(2)
    module.set_conf_store_tls.assert_called_once_with(False, "")
    raw_engine.initialize.assert_called_once_with(
        "tcp://192.168.1.10",
        "192.168.1.10",
        MEMFABRIC_ROLE_PREFILL,
        3,
        store_server_role=MEMFABRIC_ROLE_PREFILL,
        data_op_type=_FakeTransDataOpType.SDMA,
    )
    assert raw_engine.method_calls[:2] == [
        call.initialize(
            "tcp://192.168.1.10",
            "192.168.1.10",
            MEMFABRIC_ROLE_PREFILL,
            3,
            store_server_role=MEMFABRIC_ROLE_PREFILL,
            data_op_type=_FakeTransDataOpType.SDMA,
        ),
        call.get_rpc_port(),
    ]


def test_memfabric_configuration_is_idempotent_but_role_bound():
    manager = GlobalMemfabricTE()

    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="device_urma")
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="device_urma")

    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=0, transfer_protocol="device_urma")
    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=1, transfer_protocol="device_urma")
    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="sdma")


def test_memfabric_engine_is_bound_to_initial_hostname():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")
        with pytest.raises(RuntimeError, match="initialized for hostname"):
            manager.get_transfer_engine("127.0.0.2")


def test_memfabric_registers_each_region_only_once():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    raw_engine.register_memory.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")
    manager.register_buffer([100, 200], [10, 20])
    manager.register_buffer([300], [30])

    assert raw_engine.register_memory.call_args_list == [
        call(100, 10),
        call(200, 20),
    ]


@pytest.mark.parametrize(
    "role,protocol,merge",
    [
        (MEMFABRIC_ROLE_DECODE, "device_urma", True),
        (MEMFABRIC_ROLE_PREFILL, "device_urma", False),
        (MEMFABRIC_ROLE_DECODE, "device_rdma", False),
        (MEMFABRIC_ROLE_DECODE, "sdma", False),
    ],
)
def test_registration_handles_urma_page_overlap_only_for_decode(role, protocol, merge):
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    raw_engine.register_memory.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=role, device_id=0, transfer_protocol=protocol)
    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")

    # Packed C8 spans may be disjoint even though their 2 MiB registrations overlap.
    page = 2 * 1024 * 1024
    ptrs = [3 * page, page + 32, 2 * page + 32, page + 64, 6 * page]
    sizes = [page, page, page - 32, 64, 128]
    manager.register_buffer(ptrs, sizes)
    manager.register_buffer(ptrs, sizes)
    expected = [call(page + 32, 2 * page - 32), call(3 * page, page), call(6 * page, 128)]
    assert raw_engine.register_memory.call_args_list == (expected if merge else [call(*p) for p in zip(ptrs, sizes)])


def test_urma_registration_merges_chained_packed_c8_buffers():
    # Width and stride reproduce the 64K TP2 decode cache layout.
    size = 20 * (13056 + 256) * 656
    base = 0x400F6032C000
    assert _merge_urma_registration_ranges([base + size, base - size, base], [size] * 3) == [(base - size, 3 * size)]


@pytest.mark.parametrize("ptrs,sizes", [([0], [1]), ([1], [0]), ([1], [-1]), ([1], [])])
def test_urma_registration_rejects_invalid_ranges(ptrs, sizes):
    with pytest.raises(ValueError):
        _merge_urma_registration_ranges(ptrs, sizes)


def test_memfabric_rejects_registration_shape_mismatch():
    manager = GlobalMemfabricTE()

    with pytest.raises(ValueError, match="counts differ"):
        manager.register_buffer([100], [10, 20])


def test_memfabric_initialization_failure_does_not_publish_session():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 1
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with (
        patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}),
        pytest.raises(RuntimeError, match="initialization failed"),
    ):
        manager.get_transfer_engine("127.0.0.1")
    with pytest.raises(RuntimeError, match="has not been initialized"):
        _ = manager.unique_id


def test_memfabric_transfer_protocol_defaults_to_sdma():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")

    assert raw_engine.initialize.call_args.kwargs["data_op_type"] == _FakeTransDataOpType.SDMA
    assert raw_engine.initialize.call_args.kwargs["store_server_role"] == MEMFABRIC_ROLE_PREFILL


@pytest.mark.parametrize(
    "protocol,expected",
    [
        ("sdma", _FakeTransDataOpType.SDMA),
        ("device_rdma", _FakeTransDataOpType.DEVICE_RDMA),
        ("device_urma", _FakeTransDataOpType.DEVICE_URMA),
        (" DEVICE_URMA ", _FakeTransDataOpType.DEVICE_URMA),
    ],
)
def test_memfabric_transfer_protocol_from_configure(protocol, expected):
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=1, transfer_protocol=protocol)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")

    assert raw_engine.initialize.call_args.kwargs["data_op_type"] == expected


def test_memfabric_transfer_protocol_rejects_unknown_value():
    manager = GlobalMemfabricTE()

    with pytest.raises(ValueError, match="Invalid MemFabric transfer_protocol"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="rocev2")
