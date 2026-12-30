# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serialized offline PD smoke driver. Wait for a real producer result before D."""

import argparse
import json
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["p", "d"])
    parser.add_argument("run")
    parser.add_argument("--producer", required=True, help="Producer hostname or IPv4 address")
    parser.add_argument("--model", default="/model")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings without loading the model")
    args = parser.parse_args()
    role, run = args.role, args.run
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", run):
        parser.error("Use a fresh run name of up to 40 letters, digits, hyphens or underscores")
    base = Path("/exp") / run
    p = role == "p"
    kvrole = "kv_producer" if p else "kv_consumer"
    pd = {
        "kv_connector": "PD4AConnector",
        "kv_role": kvrole,
        "kv_connector_module_path": "vllm_ascend.distributed.kv_transfer.pd_pool.pd4a_connector",
        "kv_connector_extra_config": {
            "run": run,
            "meta_service_url": f"tcp://{args.producer}:47576",
            "config_store_url": f"tcp://{args.producer}:47577",
        },
    }
    att = {"indexer_kv_dtype": "int8"}
    if not p:
        att["hisparse_config"] = {"device_buffer_size": 2048, "eager_host_mirror": True}
        pd = {
            "kv_connector": "MultiConnector",
            "kv_role": kvrole,
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": kvrole,
                        "kv_connector_extra_config": {"host_pool_gib": 1},
                    },
                    pd,
                ]
            },
        }
    params = {
        "model": args.model,
        "tensor_parallel_size": 16,
        "enable_expert_parallel": True,
        "block_size": 128,
        "kv_cache_dtype": "int8",
        "quantization": "ascend",
        "max_model_len": 4096,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 4096,
        "seed": 1024,
        "enforce_eager": True,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.94,
        "trust_remote_code": True,
        "attention_config": att,
        "kv_transfer_config": pd,
    }
    if args.dry_run:
        print(json.dumps(params, indent=2))
        return
    from vllm import LLM, SamplingParams

    if (base / "stop").exists() or (base / (role + ".ready")).exists():
        parser.error("Run already exists. Choose another run name.")
    base.mkdir(exist_ok=True)
    print("PD4A BOOT", role, params, flush=True)
    llm = LLM(**params)
    print("PD4A READY", role, flush=True)
    (base / (role + ".ready")).touch()
    for seq in range(50):
        todo = base / f"{seq}.request"
        while not todo.exists() or (not p and not (base / f"{seq}.p.json").exists()):
            if (base / "stop").exists():
                return
            time.sleep(0.5)
        cfg = json.loads(todo.read_text())
        prompt = cfg["prompt"]
        start = time.time()
        out = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(temperature=0, max_tokens=1 if p else 5, ignore_eos=True),
            use_tqdm=False,
        )[0]
        result = {
            "tokens": list(out.outputs[0].token_ids),
            "text": out.outputs[0].text,
            "prompt_len": len(prompt),
            "num_cached_tokens": out.num_cached_tokens,
            "elapsed": time.time() - start,
        }
        print("PD4A RESULT", role, result, flush=True)
        temp = base / f"{seq}.{role}.tmp"
        temp.write_text(json.dumps(result))
        temp.replace(base / f"{seq}.{role}.json")


if __name__ == "__main__":
    main()
