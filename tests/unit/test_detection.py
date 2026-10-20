"""Unit tests for yoto.detection internals."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from yoto.constants import COL_CENTER_X, COL_CENTER_Y
from yoto.detection import (
    _build_apriltag_params_fast,
    _build_apriltag_params_simple,
    _crop_and_pack,
    _enhance_and_detect,
    _process_frame_cpu,
    _reproject_tags,
)


class TestBuildApriltagParams:
    """Tests for parameter builder functions."""

    def test_simple_params_has_required_keys(self) -> None:
        params = _build_apriltag_params_simple()
        required = {
            "threads",
            "decimate",
            "blur",
            "refine_edges",
            "decode_sharpening",
            "max_hamming",
            "kernel_size",
            "sigma",
            "amount",
            "contrast_factor",
        }
        assert required.issubset(set(params.keys()))

    def test_fast_params_has_contrast_method(self) -> None:
        params = _build_apriltag_params_fast()
        assert "contrast_method" in params
        assert params["contrast_method"] == "cv2"

    def test_fast_params_has_cv2_keys(self) -> None:
        params = _build_apriltag_params_fast()
        assert "cv2_alpha" in params
        assert "cv2_beta" in params

    @pytest.mark.parametrize(
        "builder", [_build_apriltag_params_simple, _build_apriltag_params_fast]
    )
    def test_default_preset_applies_unsharp(self, builder: Any) -> None:
        """Regression guard: the default presets must enable the unsharp mask.

        Both builders set ``kernel_size``/``sigma``/``amount`` but historically
        relied on ``use_unsharp`` defaulting to True. When that code default was
        flipped to False the built-in presets silently stopped sharpening,
        dropping the raw AprilTag decode rate (~58% -> ~42% on the IUSSI
        recording). This asserts the enhancement actually reaches the detector.
        """
        params = builder()
        assert params.get("use_unsharp") is True

        # A textured image so unsharp_mask actually changes pixels.
        yy, xx = np.mgrid[0:64, 0:64]
        img = ((xx * 4 + yy * 2) % 256).astype(np.uint8)

        captured: list[np.ndarray[Any, np.dtype[np.uint8]]] = []

        class _CaptureDetector:
            def detect(self, image: Any) -> list[dict[str, Any]]:
                captured.append(np.array(image))
                return []

        _enhance_and_detect(img, dict(params), _CaptureDetector())
        _enhance_and_detect(img, {**params, "use_unsharp": False}, _CaptureDetector())

        with_unsharp, without_unsharp = captured
        assert not np.array_equal(with_unsharp, without_unsharp)


class TestCropAndPack:
    """Tests for the _crop_and_pack function."""

    def test_empty_boxes_returns_none_composite(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        empty_boxes = np.empty((0, 4), dtype=np.float64)
        crops, offsets, composite, x_offsets = _crop_and_pack(
            sample_gray_image, empty_boxes, pad_ratio=0.3
        )
        assert len(crops) == 0
        assert composite is None

    def test_single_box_crop(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        boxes = np.array([[20.0, 30.0, 80.0, 90.0]], dtype=np.float64)
        crops, offsets, composite, x_offsets = _crop_and_pack(
            sample_gray_image, boxes, pad_ratio=0.1
        )
        assert len(crops) == 1
        assert composite is not None
        assert composite.ndim == 2  # grayscale input -> grayscale composite

    def test_multiple_boxes_packed_horizontally(
        self,
        sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]],
        sample_bboxes: np.ndarray[Any, np.dtype[np.float64]],
    ) -> None:
        crops, offsets, composite, x_offsets = _crop_and_pack(
            sample_gray_image, sample_bboxes, pad_ratio=0.1
        )
        assert len(crops) == 2
        assert composite is not None
        # Strip width = sum of crop widths
        total_w = sum(c.shape[1] for c in crops)
        assert composite.shape[1] == total_w

    def test_bgr_input_returns_grayscale_composite(
        self, sample_bgr_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float64)
        _, _, composite, _ = _crop_and_pack(sample_bgr_image, boxes, pad_ratio=0.0)
        assert composite is not None
        assert composite.ndim == 2  # should be grayscale

    def test_padding_clamps_to_frame_bounds(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # Box at the edge — padding shouldn't go negative
        boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
        # pad_ratio=2.0 would extend 20px past each side; the clamp keeps
        # the crop inside frame bounds.
        crops, offsets, _, _ = _crop_and_pack(sample_gray_image, boxes, pad_ratio=2.0)
        assert len(crops) == 1
        x_off, y_off = offsets[0]
        assert x_off >= 0
        assert y_off >= 0

    def test_pad_ratio_grows_box_proportionally(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # 30px box at ratio=0.5 → 15px pad each side → 60px crop.
        boxes = np.array([[40.0, 40.0, 70.0, 70.0]], dtype=np.float64)
        crops, _, _, _ = _crop_and_pack(sample_gray_image, boxes, pad_ratio=0.5)
        assert crops[0].shape[0] == 60
        assert crops[0].shape[1] == 60

    def test_pad_ratio_handles_non_square_box(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # 20x40 box at ratio=0.5 → pad_x=10, pad_y=20 → 40x80 crop.
        boxes = np.array([[40.0, 40.0, 60.0, 80.0]], dtype=np.float64)
        crops, _, _, _ = _crop_and_pack(sample_gray_image, boxes, pad_ratio=0.5)
        assert crops[0].shape == (80, 40)


class TestReprojectTags:
    """Tests for the _reproject_tags function."""

    def test_valid_tag_added_to_dict(self) -> None:
        # Crop: 60×50 placed in composite at x=0, anchored at frame
        # (100, 200).  Original YOLO box: 30 px wide × 25 px tall
        # centred at frame (130, 225) — i.e. matches the tag center
        # below so the box-offset check passes trivially.
        crop_shapes = [(50, 60)]
        canvas_x_offsets = [0]
        offsets_xy = [(100, 200)]
        boxes_np = np.array([[115.0, 213.0, 145.0, 238.0]], dtype=np.float64)
        tags = [
            {
                "id": 5,
                "center": (30.0, 25.0),
                "lb-rb-rt-lt": np.array(
                    [[25, 20], [35, 20], [35, 30], [25, 30]], dtype=np.float64
                ),
            }
        ]

        decoded, rows = _reproject_tags(
            tags, crop_shapes, canvas_x_offsets, offsets_xy, boxes_np, frame_idx=0
        )

        assert decoded == {0: 5}
        assert len(rows) == 1
        assert rows[0]["tag_id"] == 5
        # Absolute position: x_off + (cx - crop_x0) = 100 + (30 - 0) = 130
        assert rows[0][COL_CENTER_X] == pytest.approx(130.0)
        assert rows[0][COL_CENTER_Y] == pytest.approx(225.0)

    def test_tag_above_max_id_ignored(self) -> None:
        crop_shapes = [(50, 60)]
        canvas_x_offsets = [0]
        offsets_xy = [(0, 0)]
        boxes_np = np.array([[0.0, 0.0, 60.0, 50.0]], dtype=np.float64)
        tags = [
            {
                "id": 999,  # above MAX_VALID_TAG_ID
                "center": (30.0, 25.0),
                "lb-rb-rt-lt": np.array(
                    [[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64
                ),
            }
        ]

        decoded, rows = _reproject_tags(
            tags, crop_shapes, canvas_x_offsets, offsets_xy, boxes_np, frame_idx=0
        )
        assert decoded == {}
        assert rows == []

    def test_tag_far_from_box_center_dropped(self) -> None:
        # YOLO box at frame (100, 200)–(140, 240): 40×40, centre (120, 220).
        # Default max_offset_ratio=0.6 → threshold = 0.6*40 = 24 px.
        # AprilTag decoded a quad sitting in the padding region: tag
        # composite-center is (5, 5) → frame (95, 195), which is
        # sqrt(25**2 + 25**2) ≈ 35 px from the box center.  Should be
        # rejected.
        crop_shapes = [(60, 60)]
        canvas_x_offsets = [0]
        offsets_xy = [(90, 190)]
        boxes_np = np.array([[100.0, 200.0, 140.0, 240.0]], dtype=np.float64)
        tags = [
            {
                "id": 7,
                "center": (5.0, 5.0),  # frame (95, 195)
                "lb-rb-rt-lt": np.array(
                    [[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64
                ),
            }
        ]

        decoded, rows = _reproject_tags(
            tags, crop_shapes, canvas_x_offsets, offsets_xy, boxes_np, frame_idx=0
        )
        assert decoded == {}
        assert rows == []

    def test_tag_near_box_center_accepted(self) -> None:
        # Same setup but tag at composite-center (30, 30) → frame (120, 220),
        # exactly the box center.
        crop_shapes = [(60, 60)]
        canvas_x_offsets = [0]
        offsets_xy = [(90, 190)]
        boxes_np = np.array([[100.0, 200.0, 140.0, 240.0]], dtype=np.float64)
        tags = [
            {
                "id": 7,
                "center": (30.0, 30.0),
                "lb-rb-rt-lt": np.array(
                    [[25, 25], [35, 25], [35, 35], [25, 35]], dtype=np.float64
                ),
            }
        ]

        decoded, rows = _reproject_tags(
            tags, crop_shapes, canvas_x_offsets, offsets_xy, boxes_np, frame_idx=0
        )
        assert decoded == {0: 7}
        assert len(rows) == 1
        assert rows[0][COL_CENTER_X] == pytest.approx(120.0)
        assert rows[0][COL_CENTER_Y] == pytest.approx(220.0)


class TestProcessFrameCpu:
    """Tests for the full CPU frame-processing function."""

    def test_empty_detections(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        empty_boxes = np.empty((0, 4), dtype=np.float64)
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()

        detection_rows, quad_rows, yolo_rows = _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=empty_boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.3,
            apriltag_params=params,
            detector=mock_detector,
        )

        assert detection_rows == []
        assert quad_rows == []
        assert yolo_rows == []
        mock_detector.detect.assert_not_called()

    def test_with_detections_calls_detector(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float64)
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()
        mock_detector.detect.return_value = []

        mock_detector.raw_quads.return_value = []

        detection_rows, quad_rows, yolo_rows = _process_frame_cpu(
            frame_idx=42,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.3,
            apriltag_params=params,
            detector=mock_detector,
            confs_np=np.array([0.91], dtype=np.float32),
        )

        assert detection_rows == []
        assert quad_rows == []
        # All-YOLO sidecar should always have one row per YOLO box; the
        # single box decoded nothing, so it carries decoded=False and
        # tag_id=-1 — the YOLO-fill source consumed by `yoto clean`.
        assert len(yolo_rows) == 1
        assert yolo_rows[0]["decoded"] is False
        assert yolo_rows[0]["tag_id"] == -1
        assert yolo_rows[0]["confidence"] == pytest.approx(0.91, rel=1e-3)
        mock_detector.detect.assert_called_once()


# ---------------------------------------------------------------------------
# Backup tag classifier (`detect --tag-classifier`)
# ---------------------------------------------------------------------------


def test_collect_all_yolo_boxes_without_classifier_has_no_clf_columns():
    """The classifier is opt-in: off, the sidecar keeps its original shape."""
    from yoto.detection import _collect_all_yolo_boxes

    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    rows = _collect_all_yolo_boxes(boxes, None, {0: 42}, frame_idx=3)
    assert len(rows) == 2
    assert not any(k.startswith("clf_") for k in rows[0])
    assert rows[0]["tag_id"] == 42 and rows[0]["decoded"] is True
    assert rows[1]["tag_id"] == -1 and rows[1]["decoded"] is False


def test_collect_all_yolo_boxes_records_classifier_per_box():
    """Each row must carry the classifier answer for *its own* box."""
    from yoto.constants import (
        COL_CLF_BIT_MARGIN,
        COL_CLF_CONFIDENCE,
        COL_CLF_TAG_ID,
        COL_CLF_TAG_LOGIT,
        COL_CLF_TAG_PROB,
    )
    from yoto.detection import _collect_all_yolo_boxes

    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    clf = (
        np.array([7, 19], np.int64),
        np.array([0.91, 0.12], np.float32),
        np.array([0.99, 0.40], np.float32),
        np.array([2.3, 0.1], np.float32),
        np.array([36.8, 8.1], np.float32),
    )
    rows = _collect_all_yolo_boxes(boxes, None, {0: 42}, frame_idx=3, clf=clf)
    assert [r[COL_CLF_TAG_ID] for r in rows] == [7, 19]
    assert rows[0][COL_CLF_CONFIDENCE] == pytest.approx(0.91, abs=1e-6)
    assert rows[1][COL_CLF_TAG_PROB] == pytest.approx(0.40, abs=1e-6)
    # The unsquashed terms land per box too -- a presence logit the sigmoid
    # would have flattened to 1.0000 survives as its own number.
    assert rows[0][COL_CLF_TAG_LOGIT] == pytest.approx(36.8, abs=1e-5)
    assert rows[1][COL_CLF_BIT_MARGIN] == pytest.approx(0.1, abs=1e-6)
    # The AprilTag answer is untouched: the classifier never overwrites it.
    assert rows[0]["tag_id"] == 42
    assert rows[1]["tag_id"] == -1


def test_classifier_columns_are_unthresholded():
    """`detect` records, `clean` decides -- a low-confidence row still lands."""
    from yoto.constants import COL_CLF_TAG_ID
    from yoto.detection import _collect_all_yolo_boxes

    boxes = np.array([[0.0, 0.0, 10.0, 10.0]])
    clf = (
        np.array([5], np.int64),
        np.array([0.0001], np.float32),
        np.array([0.0001], np.float32),
        np.array([-3.0], np.float32),
        np.array([-9.0], np.float32),
    )
    rows = _collect_all_yolo_boxes(boxes, None, {}, frame_idx=0, clf=clf)
    assert len(rows) == 1 and rows[0][COL_CLF_TAG_ID] == 5


def test_save_clf_logits_round_trips_and_carries_frames(tmp_path):
    """The npz must reload at the right shape and keep its own frame column."""
    from yoto.constants import CLF_LOGITS_SUFFIX
    from yoto.detection import _save_clf_logits
    from yoto.tag_decode import pack_logits, unpack_logits

    rng = np.random.default_rng(3)
    raw = [rng.normal(0, 1, (n, 37)).astype(np.float32) for n in (3, 2)]
    chunks = [pack_logits(a) for a in raw]
    frames = [np.full(len(a), i, np.int64) for i, a in enumerate(raw)]
    out_pkl = str(tmp_path / "vid_apriltagDetect14.pkl.zst")
    yolo_rows = [{} for _ in range(5)]

    _save_clf_logits(chunks, frames, yolo_rows, out_pkl, "model.pt")

    path = tmp_path / f"vid_apriltagDetect14{CLF_LOGITS_SUFFIX}.npz"
    assert path.is_file()
    with np.load(path, allow_pickle=False) as z:
        assert z["logits"].shape == (5, 37)
        assert z["logits"].dtype == np.float16
        assert z["frame"].tolist() == [0, 0, 0, 1, 1]
        # A reader following the old contract divides by `scale`; 1.0 keeps
        # that arithmetic correct rather than silently rescaling the file.
        assert float(z["scale"]) == 1.0
        back = unpack_logits(z["logits"], float(z["scale"]))
    np.testing.assert_allclose(back, np.concatenate(raw), rtol=1e-3)


def test_save_clf_logits_keeps_a_presence_logit_off_the_old_ceiling(tmp_path):
    """End to end, the sidecar must preserve what detect measured.

    A presence logit of +36.8 (a readable tag) and one of +8.1 (a crop a
    person confirmed holds no tag) both clipped to the same byte under the
    retired int8 format, which is how the signal was lost between the model
    and `clean`.
    """
    from yoto.constants import CLF_LOGITS_SUFFIX
    from yoto.detection import _save_clf_logits
    from yoto.tag_decode import pack_logits, unpack_logits

    raw = np.zeros((2, 37), np.float32)
    raw[0, -1], raw[1, -1] = 36.8, 8.1
    out_pkl = str(tmp_path / "pres_apriltagDetect14.pkl.zst")
    _save_clf_logits(
        [pack_logits(raw)], [np.zeros(2, np.int64)], [{}, {}], out_pkl, None
    )
    with np.load(
        tmp_path / f"pres_apriltagDetect14{CLF_LOGITS_SUFFIX}.npz",
        allow_pickle=False,
    ) as z:
        back = unpack_logits(z["logits"], float(z["scale"]))
    assert back[0, -1] - back[1, -1] == pytest.approx(28.7, abs=0.05)


def test_save_clf_logits_handles_no_boxes(tmp_path):
    """A video where YOLO found nothing still writes a readable sidecar."""
    from yoto.constants import CLF_LOGITS_SUFFIX
    from yoto.detection import _save_clf_logits

    out_pkl = str(tmp_path / "empty_apriltagDetect14.pkl.zst")
    _save_clf_logits([], [], [], out_pkl, None)
    with np.load(
        tmp_path / f"empty_apriltagDetect14{CLF_LOGITS_SUFFIX}.npz",
        allow_pickle=False,
    ) as z:
        assert z["logits"].shape[0] == 0 and z["frame"].shape[0] == 0


def test_save_clf_logits_flags_misalignment(tmp_path, caplog):
    """Row counts that disagree with `_yolo` must be reported, not hidden."""
    import logging

    from yoto.detection import _save_clf_logits

    chunks = [np.zeros((2, 37), np.float16)]
    frames = [np.zeros(2, np.int64)]
    out_pkl = str(tmp_path / "mis_apriltagDetect14.pkl.zst")
    with caplog.at_level(logging.ERROR):
        _save_clf_logits(chunks, frames, [{}, {}, {}], out_pkl, None)
    assert "do not align" in caplog.text


def test_detect_rejects_classifier_without_nvdec():
    """The classifier needs the GPU-resident plane the portable path lacks."""
    import argparse

    from yoto.cli import _run_detect

    args = argparse.Namespace(
        debug=False,
        dataname="_apriltagDetect14",
        tag_offset_filter=True,
        max_tag_offset_ratio=0.5,
        tag_classifier="model.pt",
        use_nvdec=False,
        no_yolo=False,
        no_apriltag=False,
        video="x.mp4",
    )
    with pytest.raises(SystemExit, match="use-nvdec"):
        _run_detect(args)


def test_detect_rejects_classifier_without_yolo():
    """Without YOLO boxes there is nothing for the classifier to read."""
    import argparse

    from yoto.cli import _run_detect

    args = argparse.Namespace(
        debug=False,
        dataname="_apriltagDetect14",
        tag_offset_filter=True,
        max_tag_offset_ratio=0.5,
        tag_classifier="model.pt",
        use_nvdec=True,
        no_yolo=True,
        no_apriltag=False,
        video="x.mp4",
    )
    with pytest.raises(SystemExit, match="no-yolo"):
        _run_detect(args)


def test_no_apriltag_rejected_without_nvdec():
    """The flag only exists on the fast path, like the classifier."""
    import argparse

    from yoto.cli import _run_detect

    args = argparse.Namespace(
        debug=False,
        dataname="_apriltagDetect14",
        tag_offset_filter=True,
        max_tag_offset_ratio=0.5,
        tag_classifier=None,
        use_nvdec=False,
        no_yolo=False,
        no_apriltag=True,
        video="x.mp4",
    )
    with pytest.raises(SystemExit, match="no-apriltag"):
        _run_detect(args)


def test_no_apriltag_keeps_yolo_and_classifier_rows():
    """With the decoder off, the YOLO+classifier sidecar must still be built.

    This is the whole point of the flag: an empty main pickle but a full
    `_yolo` sidecar, so the two readers can be compared.
    """
    from yoto.constants import COL_CLF_TAG_ID
    from yoto.detection import _process_frame_precomposited

    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    clf = (
        np.array([7, 19], np.int64),
        np.array([0.9, 0.2], np.float32),
        np.array([0.99, 0.3], np.float32),
        np.array([2.0, 0.3], np.float32),
        np.array([30.0, 1.0], np.float32),
    )
    det, quads, yolo = _process_frame_precomposited(
        3,
        None,  # no composite is built when the decoder is off
        [],
        [],
        [],
        boxes,
        {},
        None,  # no detector either
        confs_np=None,
        clf=clf,
        no_apriltag=True,
    )
    assert det == [] and quads == []
    assert len(yolo) == 2
    assert [r[COL_CLF_TAG_ID] for r in yolo] == [7, 19]
    # AprilTag produced nothing, so every row is undecoded.
    assert all(r["decoded"] is False and r["tag_id"] == -1 for r in yolo)


def test_composite_is_none_still_returns_nothing_normally():
    """Without the flag, a missing composite must keep the old behaviour."""
    from yoto.detection import _process_frame_precomposited

    out = _process_frame_precomposited(0, None, [], [], [], np.zeros((0, 4)), {}, None)
    assert out == ([], [], [])


def test_image_detect_records_apriltag_params(tmp_path: Any) -> None:
    """The resolved AprilTag parameters land in attrs, preset merged in.

    Two runs whose preset file differs must be told apart from the pickles
    alone, so the params are recorded as used, not as the preset's path.
    """
    pytest.importorskip("apriltag")
    import cv2

    from yoto.detection import run_detection_images

    img = tmp_path / "blank.png"
    cv2.imwrite(str(img), np.full((64, 64, 3), 200, np.uint8))
    preset = tmp_path / "preset.json"
    preset.write_text('{"params": {"blur": 0.6, "max_hamming": 1}}')

    (df,) = run_detection_images(
        str(img), output_root=str(tmp_path), no_yolo=True, preset=str(preset)
    )

    params = df.attrs["yoto_apriltag_params"]
    assert params["blur"] == pytest.approx(0.6)
    assert params["max_hamming"] == 1
    # YOLO-only settings are absent when YOLO did not run.
    assert "yoto_conf_threshold" not in df.attrs


class TestMinimumCropSize:
    """A crop too small to decode must never reach the AprilTag library.

    The C decoder divides the image by ``decimate`` before looking for
    quads, and a decimated image only a few pixels across makes it divide
    by zero or read past the end of its buffer.  That kills the whole
    process, not just the frame — measured at 1x1 and 2x2 (SIGFPE) and
    3x3 through 5x5 (SIGSEGV) at the shipped ``decimate`` of 1.5.
    """

    def test_a_crop_thinner_than_the_minimum_never_reaches_the_detector(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # 2 px wide: YOLO firing on noise, which is what a webcam sees.
        boxes = np.array([[100.0, 100.0, 102.0, 140.0]], dtype=np.float64)
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()

        detection_rows, _quads, _yolo = _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=params,
            detector=mock_detector,
        )

        assert detection_rows == []
        mock_detector.detect.assert_not_called()

    def test_a_large_box_clamped_at_the_frame_edge_is_also_removed(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # The box is 40 px wide, but all of it except one column lies off
        # the right edge, so the *clamped* crop is 1 px.  Filtering on the
        # raw box size would miss this and crash.
        width = sample_gray_image.shape[1]
        boxes = np.array(
            [[float(width - 1), 20.0, float(width + 39), 60.0]], dtype=np.float64
        )
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()

        _rows, _quads, _yolo = _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=width,
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=params,
            detector=mock_detector,
        )

        mock_detector.detect.assert_not_called()

    def test_a_removed_box_is_still_written_to_the_yolo_sidecar(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # The sidecar stays a faithful record of what YOLO emitted.
        boxes = np.array([[100.0, 100.0, 102.0, 140.0]], dtype=np.float64)
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()

        _rows, _quads, yolo_rows = _process_frame_cpu(
            frame_idx=7,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=params,
            detector=mock_detector,
            confs_np=np.array([0.42], dtype=np.float32),
            save_yolo=True,
        )

        assert len(yolo_rows) == 1
        assert yolo_rows[0]["decoded"] is False
        assert yolo_rows[0]["tag_id"] == -1
        assert yolo_rows[0]["confidence"] == pytest.approx(0.42, rel=1e-3)

    def test_removing_a_box_does_not_misattribute_a_later_tag(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # Box 0 is degenerate and dropped; box 1 decodes.  The sidecar
        # indexes boxes positionally, so the decode must be credited to
        # box 1 — crediting box 0 is the index-desync bug this guards.
        boxes = np.array(
            [
                [100.0, 100.0, 102.0, 140.0],  # dropped: 2 px wide
                [10.0, 10.0, 60.0, 60.0],  # kept
            ],
            dtype=np.float64,
        )
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()
        mock_detector.detect.return_value = [
            {"id": 5, "center": (25.0, 35.0), "lb-rb-rt-lt": np.zeros((4, 2))}
        ]
        mock_detector.raw_quads.return_value = []

        _rows, _quads, yolo_rows = _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=params,
            detector=mock_detector,
            confs_np=np.array([0.42, 0.91], dtype=np.float32),
            save_yolo=True,
        )

        assert len(yolo_rows) == 2
        # Confidences prove the rows are still in original box order.
        assert yolo_rows[0]["confidence"] == pytest.approx(0.42, rel=1e-3)
        assert yolo_rows[1]["confidence"] == pytest.approx(0.91, rel=1e-3)
        assert yolo_rows[0]["decoded"] is False, "the dropped box decoded nothing"

    def test_the_minimum_scales_with_decimate(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        # A 20 px crop is fine at decimate 1.0 but decimates to 2.5 px at
        # decimate 8, which is inside the crash range.
        boxes = np.array([[10.0, 10.0, 30.0, 30.0]], dtype=np.float64)

        gentle = _build_apriltag_params_simple()
        gentle["decimate"] = 1.0
        detector_gentle = MagicMock()
        detector_gentle.detect.return_value = []
        detector_gentle.raw_quads.return_value = []
        _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=gentle,
            detector=detector_gentle,
        )
        detector_gentle.detect.assert_called_once()

        harsh = _build_apriltag_params_simple()
        harsh["decimate"] = 8.0
        detector_harsh = MagicMock()
        _process_frame_cpu(
            frame_idx=0,
            frame=sample_gray_image,
            boxes_np=boxes,
            frame_width=sample_gray_image.shape[1],
            frame_height=sample_gray_image.shape[0],
            pad_ratio=0.0,
            apriltag_params=harsh,
            detector=detector_harsh,
        )
        detector_harsh.detect.assert_not_called()

    def test_min_crop_px_raises_the_floor_but_cannot_lower_it(
        self, sample_gray_image: np.ndarray[Any, np.dtype[np.uint8]]
    ) -> None:
        from yoto.detection import _resolve_min_crop_px

        params = _build_apriltag_params_simple()
        params["decimate"] = 2.0

        derived = _resolve_min_crop_px(params, 0)
        assert derived == 8, "4 x decimate"
        assert _resolve_min_crop_px(params, 20) == 20, "an explicit value may raise it"
        assert _resolve_min_crop_px(params, 1) == derived, "but never lower it"

    def test_a_degenerate_composite_never_reaches_the_c_library(self) -> None:
        # The backstop: whatever a caller does upstream, the image handed
        # to detect() is never small enough to crash the process.
        params = _build_apriltag_params_simple()
        mock_detector = MagicMock()

        tags, quads = _enhance_and_detect(
            np.zeros((2, 2), dtype=np.uint8), params, mock_detector
        )

        assert tags == []
        assert quads == []
        mock_detector.detect.assert_not_called()
