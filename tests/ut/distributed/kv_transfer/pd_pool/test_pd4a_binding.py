# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check logical row-to-GVA translation and read-only enforcement without a card."""

import unittest
from types import SimpleNamespace

import numpy as np
from vllm.v1.hisparse.imported_pages import ImportedPages

from vllm_ascend.distributed.kv_transfer.pd_pool.pd4a_binding import PD4ABinding


class TestExternalBinding(unittest.TestCase):
    def setUp(self):
        cfg = SimpleNamespace(
            host_group_ids=[0],
            kv_cache_groups=[SimpleNamespace(block_size=128)],
            hisparse_host_num_blocks=32,
        )
        self.binding = PD4ABinding(cfg, 1 << 30)
        self.binding.table = ImportedPages.bind(
            "cpu",
            128,
            656,
            32,
            ["a", "b"],
            ["k"],
            [19],
            [0x400000000],
            [2 * 128 * 656],
            object(),
        )
        self.binding.gvas[19] = 0x1000A3000
        self.binding.gvas[23] = 0x300005000
        self.binding.private = {23}

    def test_dma(self):
        self.assertEqual(
            self.binding.row_addresses("b", np.array([19 * 128 + 44]), 1, 128)[0],
            0x1000A3000 + 128 * 656 + 44 * 656,
        )
        self.assertEqual(
            self.binding.row_addresses("a", np.array([23 * 128 + 1]), 3, 128, writing=True)[0],
            0x300005000 + 656,
        )

    def test_bad_rows(self):
        for page, off, count, write in [
            (0, 1, 1, False),
            (19, 0, 1, True),
            (23, 127, 2, True),
            (15, 2, 5, False),
            (32, 0, 1, False),
        ]:
            with self.subTest(page=page), self.assertRaises(RuntimeError):
                self.binding.row_addresses("a", np.array([page * 128 + off]), count, 128, writing=write)


if __name__ == "__main__":
    unittest.main()
