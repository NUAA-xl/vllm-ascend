# PD4A shared Host KV debug run

This opt-in offline example runs one cold request at a time on two A3 hosts.
Each engine uses 16 NPUs, TP16, expert parallelism and eager execution.
Use the same trusted GLM-5.3 W8A8C8 checkpoint on both hosts, with 78 packed
Main KV layers, 21 indexers, 128-token pages and TopK 2048. The producer's
TP0 publishes replicated MLA pages once. Each decode rank leases the objects,
resolves its own device addresses and gathers missing rows. Indexer data and
the writable tail have separate copy paths.

This is an experimental debug connector. Keep the pool dedicated and below
capacity. The driver uses a shared directory for request and handoff metadata.
It does not implement production scheduling, page migration, lease renewal,
preemption, or publication of new decode pages for subsequent requests.
Treat generated tokens as smoke results. First-token differences have occurred.

## Paired revisions

Use the `pd_unipool` branches of [vLLM](https://github.com/NUAA-xl/vllm/tree/pd_unipool)
and [vllm-ascend](https://github.com/NUAA-xl/vllm-ascend/tree/pd_unipool).
The [matching vLLM commit](https://github.com/NUAA-xl/vllm/commit/dc1717f551dfb452fe6a212c38a36823e85234d6)
includes the [HiSparse V2 PR](https://github.com/Au21ke-1/vllm/pull/1) through
`5f8a319014`, whose tree matches R2 `298d36b4`. Ascend includes
[#21000](https://github.com/vllm-project/vllm-ascend/pull/21000),
[#25285](https://github.com/vllm-project/vllm-ascend/pull/25285),
[#25343](https://github.com/vllm-project/vllm-ascend/pull/25343) and the
[BM adapter](https://gitcode.com/wangxh-07/vllm-ascend/commit/43f03c5590665414bfdd03d90f61047566cecea5)
as `9a1096287`. Do not reapply those changes.

## SDK build

Use a clean Linux AArch64 A3 build environment with CANN 9.3.0.P036,
Python 3.12, CMake, Ninja, a C++ toolchain, pybind11 and wheel. Source
the CANN setup scripts first. In a fresh working directory with the two
framework checkouts, run the following in a dedicated Python environment.
The wheel version alone does not identify the correct code.

```bash
set -eu
EXAMPLE=$(realpath vllm-ascend/examples/pd4a)
git clone -b pd_unipool https://gitcode.com/wangxh-07/memfabric_hybrid.git
git -C memfabric_hybrid checkout 35b4be22ace0d3017cd5916280d2ee6af272422a
git clone -b pd_pool https://gitcode.com/wangxh-07/memcache.git
git -C memcache checkout a667c73cff0c9f1b133e4a0e0cef7bc86f8da749
git -C memcache submodule update --init --recursive -- 3rdparty
git -C memcache apply --check "$EXAMPLE/handle-rank.patch"
git -C memcache apply "$EXAMPLE/handle-rank.patch"
export PYTHON_HOME="$(python -c 'import sys; print(sys.prefix)')"
export CMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
(cd memfabric_hybrid && bash script/build_and_pack_run.sh --build_hcom OFF)
python -m pip install --force-reinstall --no-deps memfabric_hybrid/output/memfabric_hybrid/wheel/*.whl
echo 'set(MMC_ENABLE_KV_EVENTS OFF CACHE BOOL "PD DRAM experiment" FORCE)' > pd.cmake
(cd memcache && CMAKE_TOOLCHAIN_FILE="$PWD/../pd.cmake" bash script/build_and_pack_run.sh --build_ubsio OFF --build_test OFF)
python -m pip install --force-reinstall --no-deps memcache/output/memcache/wheel/*.whl
mfcli kernel install --soc-version A3
```

Apply the [rank fix](handle-rank.patch) only to the pinned MemCache source.
The automatic BM rank is available on the joined handle. Reading the global
rank before creation returned an invalid ID in the unpatched build. Install
the same built wheels and A3 extensions on both machines. Confirm that
`DistributedObjectStore.sparse_copy`, `bm.BigMemory.sparse_copy` and
`bm.BigMemory.gva_to_va` are available. Check that the installed
`memfabric_hybrid/lib/libmf_hybm_aiv_sparse_copy.so` exists.
The example passes LocalConfig directly with device SDMA, 56-bit GVA off
and Host VA mapping on. Each participating rank contributes 1 GiB.

## Run

On each host use a compatible vLLM Ascend A3 runtime. With the tested r406
image, its native extensions under `/vllm-workspace` can be reused by running
[stage.sh](stage.sh) from the parent of the two checkouts. This exports both
committed trees and links the native extensions into a fresh staging folder.
Skip this step when the paired source revisions are already installed.

```bash
bash vllm-ascend/examples/pd4a/stage.sh vllm vllm-ascend /tmp/pd4a-src
export PYTHONPATH="/tmp/pd4a-src:${PYTHONPATH:-}"
cd vllm-ascend/examples/pd4a
python engine.py d smoke --producer 127.0.0.1 --dry-run
```

Mount a trusted writable shared directory at `/exp` on both hosts. Make the
model available as `/model` or supply `--model` to both engines and submit.
Only use a trusted checkpoint because remote model code is enabled.
Reserve 16 devices per host. Set `P_IP` to the producer address on both
machines, `LOCAL_IP` to the address of the current host and `IFACE` to
the local network interface. Use the same fresh `RUN` value on both sides.
Allow the two hosts to reach TCP ports 47576 and 47577 on P.

```bash
export RUN=smoke01
export HCCL_IF_IP="$LOCAL_IP" VLLM_HOST_IP="$LOCAL_IP"
export HCCL_SOCKET_IFNAME="$IFACE" GLOO_SOCKET_IFNAME="$IFACE"
export HCCL_BUFFSIZE=128 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_WORKER_MULTIPROC_METHOD=spawn ACL_OP_INIT_MODE=1 TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "/exp/$RUN"
```

Run these commands in separate terminals using that setup. Start the
metadata service on P first, then launch P and D on their respective hosts.

```bash
python -u meta.py --producer "$P_IP"
python -u engine.py p "$RUN" --producer "$P_IP" >"/exp/$RUN/$RUN.p.log" 2>&1
python -u engine.py d "$RUN" --producer "$P_IP" >"/exp/$RUN/$RUN.d.log" 2>&1
```

After both ready markers exist, submit the seven lengths in sequence.
Each run needs unique prompts. Keep the logs and manifests for diagnosis.

```bash
set -e
seq=0
for n in 385 300 384 128 129 2305 3969; do
    python submit.py "$RUN" --seq "$seq" --length "$n"
    timeout 300 bash -c 'until test -s "$1"; do sleep 1; done' _ "/exp/$RUN/$seq.d.json"
    seq=$((seq+1))
done
python check_run.py "/exp/$RUN"
touch "/exp/$RUN/stop"
```

Stop the dedicated metadata process after both engines exit. On failure
inspect both logs, signal the surviving driver with the same stop file,
and use a fresh run and a fresh metadata service for retries.
The checker reports remote rows, tail rows, first-token equality and the
number of parseable rank messages. Concurrent logging can interleave lines.
The 128-token control has no borrowed full page. Long prompts exercise
repeated remote misses. The default synthetic text can be changed with
`--context` and `--question`. No device logs or model weights are shipped.
