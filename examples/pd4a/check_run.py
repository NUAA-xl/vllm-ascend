# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check measured handoffs against the request, logs and generated tokens."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path


def check(base):
    run = base.name
    p, d = [(base / f"{run}.{r}.log").read_text(encoding="utf-8", errors="replace") for r in ("p", "d")]
    imports = d.split("PD4A ALLOC False ")[1:]
    results = []
    for seq, path in enumerate(sorted(base.glob("*.request"), key=lambda f: int(f.stem))):
        tokens = json.loads(path.read_text())["prompt"]
        n = len(tokens)
        h = hashlib.sha256(struct.pack(f"<{n}I", *tokens)).hexdigest()
        assert path.stem == str(seq)
        pages, tail = divmod(n - 1, 128)
        info = json.loads((base / f"{run}-{h}.manifest").read_text())
        assert len(info["main"]) == 78 and len(info["index"]) == 21
        output = [json.loads((base / f"{seq}.{r}.json").read_text()) for r in ("p", "d")]
        pub = re.search(f"PD4A PUBLISHED {h} " + r"(\d+) (\d+) (\d+)", p)
        assert pub and int(pub[1]) == pages * 128 * 656 * 78 and int(pub[3]) == pages
        assert int(pub[2]) == (n - 1) * 130 * 21
        before, after = output
        assert before["prompt_len"] == after["prompt_len"] == n
        assert len(before["tokens"]) == 1 and len(after["tokens"]) == 5
        assert after["num_cached_tokens"] == n - 1
        lines = imports[seq].split("PD4A RESULT d", 1)[0]
        request = lines.split()[0]
        ranks = set(
            map(
                int,
                re.findall(r"PD4A IMPORTED (\d+) " + re.escape(request) + r" ", lines),
            )
        )
        records = re.findall(r"PD4A GATHER (\S+) (compact|plan) (\d+) remote (\d+)", lines)
        assert any(int(r[3]) > 0 for r in records) == (pages > 0)
        if tail:
            assert f"inherited {tail} source_rows {tail + 1} bytes {tail * 656 * 78}" in lines
        if "PD4A ADDRESS ONLY" in d:
            assert "tensor_bytes=0" in d
            assert "PD4A PRIVATE WRITE" in lines
        assert "main_get_bytes=0" in lines
        summary = {
            "prompt": n,
            "imported": n - 1,
            "main_bytes": int(pub[1]),
            "full_pages": pages,
            "tail_rows": tail,
            "index_bytes": int(pub[2]),
            "rank_log_count": len(ranks),
            "first_token_equal": before["tokens"][0] == after["tokens"][0],
            "tokens": after["tokens"],
            "text": after["text"],
            "layer0_remote_rows": [int(r[3]) for r in records if r[0] == "model.layers.0.self_attn.attn"],
        }
        print(json.dumps(summary, ensure_ascii=False))
        results.append(summary)
    if not results:
        raise RuntimeError("No completed requests")
    (base / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    check(parser.parse_args().base)
