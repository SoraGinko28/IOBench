import torch

from asb_ckpt.engines.native_dcp import pattern, tiles
from asb_ckpt.patterns import fill_prng


def test_ranges():
    full = bytearray(12000)
    fill_prng(full, "param")
    for offset in [1, 7, 4095, 4101, 8192]:
        b = bytearray(129)
        fill_prng(b, "param", offset)
        assert b == full[offset : offset + 129]


def test_column_tiles():
    full = pattern("k", (17, 43), (0, 0), (17, 43), torch.int32)
    for c in tiles((2, 7), (12, 19), 11):
        a, b = c.offsets
        h, w = c.sizes
        assert h * w <= 11
        assert torch.equal(
            pattern("k", full.shape, c.offsets, c.sizes, full.dtype),
            full[a : a + h, b : b + w],
        )
