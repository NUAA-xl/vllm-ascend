# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private two-node MemCache service for rank 0 P and 16 D ranks."""

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--producer", required=True, help="Producer IP reachable from both ranks")
args = parser.parse_args()

from memcache_hybrid import MetaConfig, MetaService  # noqa: E402

cfg = MetaConfig()
cfg.meta_service_url = f"tcp://{args.producer}:47576"
cfg.config_store_url = f"tcp://{args.producer}:47577"
cfg.metrics_url = "http://127.0.0.1:47578"
cfg.world_size = 17
cfg.alloc_strategy = 0
cfg.log_level = "info"
cfg.log_output_target = "both"
cfg.log_path = "/tmp"
if MetaService.setup(cfg):
    raise RuntimeError("PD4A meta startup failed")
MetaService.main()
