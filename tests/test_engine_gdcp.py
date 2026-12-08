import pytest


def test_checked_accessor_rejects_compensating_duplicate(tmp_path, monkeypatch):
    import ctypes
    from types import SimpleNamespace

    import torch
    from gdcp import FSDP2Checkpointer
    from gdtensor.builder import Ok

    from asb_ckpt.engines.gdcp_engine import GDCP

    def load(path, state, *, data_accessor):
        keys = ["a.step", "b.step"]
        acc = data_accessor(
            SimpleNamespace(
                mode="load",
                tensors={k: torch.tensor(7.0) for k in keys},
                ownership={key: [(0, 4)] for key in keys},
                local_offset=lambda *args: 0,
            )
        )
        rng = SimpleNamespace(global_tensor_id=keys[0], global_tensor_offset=0, size=4)
        expected = torch.tensor(7.0)

        def receive(ptr, n):
            ctypes.memmove(ptr, expected.data_ptr(), n)
            return Ok(None)

        for _ in keys:
            assert isinstance(acc.write_from_buffer(rng, receive), Ok)
        assert acc.loaded_bytes == acc.verified_bytes == sum(acc.tensor_bytes.values())

    monkeypatch.setattr(FSDP2Checkpointer, "load", load)
    with pytest.raises(
        ValueError, match=r"a.step: expected 4 bytes, loaded 8, verified 8"
    ):
        GDCP().transfer(
            "load", tmp_path, torch.nn.Linear(1, 1, device="meta"), None, "safetensors"
        )


@pytest.mark.parametrize("fmt", ["safetensors", "dcp", "hf"])
def test_gdcp_reshard(fmt, roundtrip):
    roundtrip("gdcp", fmt)
