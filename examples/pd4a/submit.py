# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish one prompt to the serialized P and D drivers."""

import argparse
import json
import re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--length", type=int, default=385)
p.add_argument("--seq", type=int, default=0)
p.add_argument("--model", default="/model")
p.add_argument("--context", default="Paris is the capital of France. London is the capital of the United Kingdom. ")
p.add_argument("--question", default="What is the capital of France? Answer:")
opts = p.parse_args()
if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", opts.run) or not 0 <= opts.seq < 50:
    p.error("Invalid run or sequence number")
from tokenizers import Tokenizer  # noqa: E402

if opts.length < 128 or opts.length > 4091:
    p.error("need at least 128 tokens, with room for five decode steps")

base = Path("/exp") / opts.run
tok = Tokenizer.from_file(str(Path(opts.model) / "tokenizer.json"))
prefix = tok.encode(opts.context, add_special_tokens=False).ids
suffix = tok.encode(opts.question, add_special_tokens=False).ids
if not prefix or len(suffix) > opts.length:
    p.error("Provide nonempty context and a question that fits the prompt")
prompt = (prefix * (opts.length // len(prefix) + 1))[: opts.length - len(suffix)] + suffix
assert len(prompt) == opts.length
target = base / f"{opts.seq}.request"
if target.exists():
    raise FileExistsError(target)
temp = target.with_suffix(".tmp")
temp.write_text(json.dumps({"prompt": prompt}))
temp.rename(target)
print("submitted", target, len(prompt))
