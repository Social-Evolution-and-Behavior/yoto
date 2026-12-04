"""Unit tests for yoto.tuning.tag_classifier."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from yoto.tuning.tag_classifier import train_classifier  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fast mode needs CUDA")
def test_training_leaves_the_backend_switches_as_it_found_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # cuDNN autotuning left on re-tunes for every new batch size, and
    # inference batches change size every call: calibration in the same
    # process ran 16x slower.  A run that fails must restore them too.
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    with pytest.raises(FileNotFoundError):
        train_classifier(tmp_path / "no_pool", tmp_path / "m.pt", fast=True)
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
