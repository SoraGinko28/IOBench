def test_native_reshard(roundtrip):
    root = roundtrip("dcp", "dcp")
    assert (root / ".metadata").is_file()
    assert len(list(root.glob("*.distcp"))) == 2


def test_cpu_step_saved_and_checked(tmp_path):
    import pytest
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException

    from asb_ckpt.engines.native_dcp import NativeDCP

    model = torch.nn.Linear(1, 1, bias=False, device="meta")
    optim = torch.optim.AdamW(model.parameters())
    step = torch.tensor(7.0)
    optim.state[model.weight] = {"step": step}
    impl = NativeDCP()
    impl.transfer("save", tmp_path, model, optim, "dcp")
    target = {"optimizer.weight.step": torch.tensor(-1.0)}
    dcp.load(target, checkpoint_id=tmp_path, no_dist=True)
    assert target["optimizer.weight.step"].item() == 7.0
    assert impl.transfer("load", tmp_path, model, optim, "dcp")["byte_verified"]
    target["optimizer.weight.step"].fill_(8.0)
    target["model.weight"] = torch.empty(1, 1)
    dcp.load(
        {"model.weight": target["model.weight"]}, checkpoint_id=tmp_path, no_dist=True
    )
    bad = tmp_path / "bad"
    dcp.save(target, checkpoint_id=bad, no_dist=True)
    with pytest.raises(
        CheckpointException, match="byte mismatch in optimizer.weight.step"
    ):
        impl.transfer("load", bad, model, optim, "dcp")


def test_native_omission_compensated_by_duplicate(tmp_path, monkeypatch):
    import pytest
    import torch

    from asb_ckpt.engines.native_dcp import Load, NativeDCP

    model = torch.nn.Linear(1, 1, device="meta")
    impl = NativeDCP()
    impl.transfer("save", tmp_path, model, None, "dcp")
    commit = Load.commit_tensor

    def omit_and_duplicate(self, req, tensor):
        if req.dest_index.fqn == "model.bias":
            commit(self, req, tensor)
            commit(self, req, tensor)

    monkeypatch.setattr(Load, "commit_tensor", omit_and_duplicate)
    with pytest.raises(ValueError, match="expected 4 bytes, received (0|8)"):
        impl.transfer("load", tmp_path, model, None, "dcp")


def test_stock_reader_and_corrupt_payload(tmp_path):
    import pytest
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException

    from asb_ckpt.engines.native_dcp import BLOCK, NativeDCP, pattern

    model = torch.nn.Linear(1025, 1025, bias=False, device="meta")
    engine = NativeDCP()
    engine.transfer("save", tmp_path, model, None, "dcp")
    reader = dcp.FileSystemReader(tmp_path)
    md = reader.read_metadata().state_dict_metadata["model.weight"]
    assert len(md.chunks) > 1
    assert all(c.sizes.numel() * 4 <= BLOCK for c in md.chunks)
    target = {"model.weight": torch.empty_like(model.weight, device="cpu")}
    dcp.load(target, storage_reader=reader, no_dist=True)
    actual = target["model.weight"]
    expected = pattern("model.weight", actual.shape, (0, 0), actual.shape, actual.dtype)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    # Change one byte inside the ZIP tensor storage, preserving the record layout.
    file = next(tmp_path.glob("*.distcp"))
    contents = file.read_bytes()
    needle = actual.view(torch.uint8).flatten()[:64].numpy().tobytes()
    start = contents.index(needle)
    with file.open("r+b") as stream:
        stream.seek(start)
        stream.write(bytes([needle[0] ^ 1]))
    with pytest.raises(CheckpointException, match="byte mismatch"):
        engine.transfer("load", tmp_path, model, None, "dcp")
