"""LiveClassifier: every box of a frame read, failures never fatal."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yoto.constants import LIVE_CLF_AGREE_WINDOW  # noqa: E402
from yoto.live.classifier import CLF_ROW_COLUMNS, LiveClassifier  # noqa: E402

# A 4-bit codebook of three ids; the fake model always answers id 1.
_BITS = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)


class _Fixed(torch.nn.Module):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail

    def forward(self, x):  # type: ignore[no-untyped-def]
        if self.fail:
            raise RuntimeError("boom")
        n = x.shape[0]
        bits = (_BITS[1] * 2 - 1) * 8.0
        return torch.cat([bits.repeat(n, 1), torch.full((n, 1), 8.0)], 1)


def _clf(fail: bool = False) -> LiveClassifier:
    ck = {
        "family": "tag36h11",
        "n_ids": 3,
        "threshold_99": 0.5,
        "tta": False,
        "crop_px": 48,
        "crop_pad_ratio": 0.34,
    }

    def loader(path, device):  # type: ignore[no-untyped-def]
        return _Fixed(fail), ck, _BITS.to(device)

    return LiveClassifier("fake.pt", device="cpu", loader=loader)


@pytest.fixture(autouse=True)
def _fake_codebook(monkeypatch):  # type: ignore[no-untyped-def]
    import yoto.tag_model as tm

    monkeypatch.setattr(tm, "codebook_bits", lambda fam, n: _BITS.numpy())


def _rows(n: int) -> list[dict]:
    return [
        {
            "box_x1": 40.0 + 30 * k,
            "box_y1": 40.0,
            "box_x2": 60.0 + 30 * k,
            "box_y2": 60.0,
            "decoded": False,
        }
        for k in range(n)
    ]


def test_classify_adds_columns_and_returns_aligned_logits():
    c = _clf()
    rows = _rows(3)
    logits = c.classify(np.zeros((200, 200), np.uint8), rows)
    assert logits.shape == (3, c.n_logits) and logits.dtype == np.float16
    for r in rows:
        assert all(col in r for col in CLF_ROW_COLUMNS)
        assert r["clf_tag_id"] == 1 and r["clf_confidence"] > 0.9


def test_classify_no_rows():
    c = _clf()
    assert c.classify(np.zeros((50, 50), np.uint8), []).shape == (0, c.n_logits)


def test_classify_error_gives_nan():
    c = _clf(fail=True)
    rows = _rows(2)
    logits = c.classify(np.zeros((200, 200), np.uint8), rows)
    assert logits.shape == (2, c.n_logits) and np.isnan(logits.astype(float)).all()
    assert all(r["clf_tag_id"] == -1 and np.isnan(r["clf_confidence"]) for r in rows)
    assert c.failed_frames == 1


def test_gray_and_bgr_same():
    c = _clf()
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 255, (200, 200), dtype=np.uint8)
    a, b = _rows(2), _rows(2)
    la = c.classify(gray, a)
    lb = c.classify(np.repeat(gray[:, :, None], 3, 2), b)
    assert np.array_equal(la, lb)
    assert [r["clf_confidence"] for r in a] == [r["clf_confidence"] for r in b]


def test_agreement_counts_only_decoded_boxes():
    c = _clf()
    rows = [
        {"decoded": True, "tag_id": 5, "clf_tag_id": 5, "clf_confidence": 0.9},
        {"decoded": True, "tag_id": 6, "clf_tag_id": 6, "clf_confidence": 0.8},
        {"decoded": True, "tag_id": 7, "clf_tag_id": 9, "clf_confidence": 0.95},
        {"decoded": True, "tag_id": 8, "clf_tag_id": 8, "clf_confidence": 0.2},
        {"decoded": False, "tag_id": None, "clf_tag_id": 3, "clf_confidence": 0.9},
    ]
    c.record_agreement(rows, 0.5)
    assert c.agreement() == {"n": 4, "same": 0.5, "other": 0.25}
    for _ in range(LIVE_CLF_AGREE_WINDOW):
        c.record_agreement(rows[:1], 0.5)
    assert c.agreement() == {"n": LIVE_CLF_AGREE_WINDOW, "same": 1.0, "other": 0.0}
