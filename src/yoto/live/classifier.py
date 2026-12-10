"""The tag classifier inside a live session.

Every YOLO box of a frame is read in one batch, from the frame's own
pixels only: no neighbouring frames, the same rule as ``detect``.  The
crop is ``detect``'s box-relative crop (padding and size from the
checkpoint), cut from the frame's luma.  A frame that fails is given
empty answers rather than stopping the session, so the saved logits still
line up row for row with the ``_yolo`` rows.

The agreement meter is the only ground truth available on live pixels:
on the boxes AprilTag did read, how often the classifier names the same
tag, and how often a different one, above the cut-off.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Deque

import numpy as np

from yoto.constants import (
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CLF_BIT_MARGIN,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_ID,
    COL_CLF_TAG_LOGIT,
    COL_CLF_TAG_PROB,
    LIVE_CLF_AGREE_WINDOW,
)

logger = logging.getLogger(__name__)

#: The classifier columns added to every ``_yolo`` row, in ``detect``'s order.
CLF_ROW_COLUMNS: tuple[str, ...] = (
    COL_CLF_TAG_ID,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_PROB,
    COL_CLF_BIT_MARGIN,
    COL_CLF_TAG_LOGIT,
)

#: Seconds between two warnings about a failing frame.
_WARN_EVERY_S = 60.0


class LiveClassifier:
    """One loaded checkpoint, reading the boxes of one frame at a time."""

    def __init__(
        self,
        path: str,
        *,
        tta: bool | None = None,
        device: Any = None,
        loader: Callable[[str, Any], tuple[Any, dict[str, Any], Any]] | None = None,
    ) -> None:
        import torch

        from yoto.tag_decode import crop_pad_of, crop_px_of, load_classifier, tta_of
        from yoto.tag_model import codebook_bits

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        load = loader if loader is not None else load_classifier
        self.model, ck, self.bits = load(path, self.device)
        self.path = str(path)
        self.family = str(ck.get("family") or "")
        self.n_ids = int(ck.get("n_ids") or 0)
        thr = ck.get("threshold_99")
        self.threshold: float | None = None if thr is None else float(thr)
        self.crop_px = crop_px_of(ck)
        self.crop_pad = crop_pad_of(ck)
        self.tta = tta_of(ck) if tta is None else bool(tta)
        if self.bits is not None:
            self.n_logits = int(self.bits.shape[1]) + 1
            self.codebook: np.ndarray | None = codebook_bits(
                self.family, self.n_ids
            ).astype(np.float32)
        else:
            self.n_logits = int(ck.get("n_classes") or 0)
            self.codebook = None
        self._agree: Deque[int] = deque(maxlen=LIVE_CLF_AGREE_WINDOW)
        self._agree_lock = threading.Lock()
        self._last_warn = 0.0
        self.failed_frames = 0

    @property
    def on_gpu(self) -> bool:
        return self.device.type == "cuda"

    def classify(self, image: np.ndarray, yolo_rows: list[dict[str, Any]]) -> Any:
        """Add the classifier columns to every row; return the logits.

        The logits are ``(len(yolo_rows), n_logits)`` float16, row-aligned
        with *yolo_rows*.  Never raises: a failure gives NaN answers.
        """
        n = len(yolo_rows)
        if n == 0:
            return np.zeros((0, self.n_logits), np.float16)
        try:
            pred = self._predict(image, yolo_rows)
        except Exception as exc:  # noqa: BLE001 - the session must go on
            self.failed_frames += 1
            now = time.monotonic()
            if now - self._last_warn >= _WARN_EVERY_S:
                self._last_warn = now
                logger.warning("Tag classifier failed on a frame: %s", exc)
            for row in yolo_rows:
                row[COL_CLF_TAG_ID] = -1
                for col in CLF_ROW_COLUMNS[1:]:
                    row[col] = float("nan")
            return np.full((n, self.n_logits), np.nan, np.float16)
        for k, row in enumerate(yolo_rows):
            row[COL_CLF_TAG_ID] = int(pred.tag_id[k])
            row[COL_CLF_CONFIDENCE] = float(pred.confidence[k])
            row[COL_CLF_TAG_PROB] = float(pred.tag_prob[k])
            row[COL_CLF_BIT_MARGIN] = float(pred.bit_margin[k])
            row[COL_CLF_TAG_LOGIT] = float(pred.tag_logit[k])
        return np.asarray(pred.logits, np.float32).astype(np.float16)

    def _predict(self, image: np.ndarray, yolo_rows: list[dict[str, Any]]) -> Any:
        import cv2
        import torch

        from yoto.tag_decode import classify_crops, gather_boxes

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        plane = torch.from_numpy(np.ascontiguousarray(gray)).to(self.device)
        box = np.array(
            [
                [r[COL_BOX_X1], r[COL_BOX_Y1], r[COL_BOX_X2], r[COL_BOX_Y2]]
                for r in yolo_rows
            ],
            np.float32,
        )
        d = torch.from_numpy(box).to(self.device)
        # Scale from the box, as detect does; the padding is the model's,
        # not this session's --pad-ratio.
        grow = 1.0 + 2.0 * self.crop_pad
        cx = (d[:, 0] + d[:, 2]) * 0.5
        cy = (d[:, 1] + d[:, 3]) * 0.5
        bw = (d[:, 2] - d[:, 0]) * grow
        bh = (d[:, 3] - d[:, 1]) * grow
        crops = gather_boxes(plane, cx, cy, bw, bh, self.crop_px)
        return classify_crops(self.model, crops, self.bits, None, self.tta)

    # -- agreement meter ----------------------------------------------------

    def record_agreement(self, yolo_rows: list[dict[str, Any]], cutoff: float) -> None:
        """Count the decoded boxes of one frame (1 same, 2 other, 0 no answer)."""
        marks: list[int] = []
        for row in yolo_rows:
            if not row.get("decoded"):
                continue
            tag = row.get("tag_id")
            conf = row.get(COL_CLF_CONFIDENCE)
            if tag is None or tag != tag:
                continue
            if conf is None or not conf >= cutoff:
                marks.append(0)
            elif int(row.get(COL_CLF_TAG_ID, -1)) == int(tag):
                marks.append(1)
            else:
                marks.append(2)
        if marks:
            with self._agree_lock:
                self._agree.extend(marks)

    def agreement(self) -> dict[str, Any]:
        """``{"n", "same", "other"}`` over the last decoded boxes."""
        with self._agree_lock:
            marks = list(self._agree)
        n = len(marks)
        if n == 0:
            return {"n": 0, "same": None, "other": None}
        return {
            "n": n,
            "same": marks.count(1) / n,
            "other": marks.count(2) / n,
        }
