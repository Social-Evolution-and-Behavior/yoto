from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from yoto.tuning.optimize import (  # noqa: E402
    _image_score,
    _load_image_paths,
)
from yoto.tuning.preprocess import preprocess_composite  # noqa: E402


def test_image_score_rewards_distinct_penalizes_duplicates():
    # Pure distinct decodes score 1:1.
    assert _image_score(10, 0) == pytest.approx(10.0)
    # Duplicate decodes shave 0.2 each off the score.
    assert _image_score(10, 5) == pytest.approx(9.0)
    # More distinct always beats fewer, duplicates held equal.
    assert _image_score(12, 2) > _image_score(8, 2)


def test_load_image_paths_single_file(tmp_path):
    img = tmp_path / "one.png"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), dtype=np.uint8))
    assert _load_image_paths(img) == [img]


def test_load_image_paths_directory_sorted_and_filtered(tmp_path):
    # Two images plus a non-image file that must be ignored.
    for name in ("b.jpg", "a.png"):
        cv2.imwrite(str(tmp_path / name), np.zeros((8, 8, 3), dtype=np.uint8))
    (tmp_path / "notes.txt").write_text("ignore me")
    paths = _load_image_paths(tmp_path)
    assert [p.name for p in paths] == ["a.png", "b.jpg"]


def test_load_image_paths_empty_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_image_paths(tmp_path)


def test_load_image_paths_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_image_paths(tmp_path / "does_not_exist")


class TestKernelSizeForms:
    """`kernel_size` reaches the preprocessor in either of its two forms.

    A preset JSON stores one number, the detect pipeline's own default
    dicts store a (width, height) pair, and `compare-presets` merges the
    two to show what `yoto detect` would actually run -- so both forms
    must survive the shared preprocessing path.
    """

    PARAMS = {"use_unsharp": True, "sigma": 2.0, "amount": 1.5}

    def _run(self, kernel_size):
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        img[8:24, 8:24] = 255
        return preprocess_composite(img, {**self.PARAMS, "kernel_size": kernel_size})

    def test_a_scalar_kernel_is_squared(self) -> None:
        assert self._run(7).shape == (32, 32)

    def test_a_tuple_kernel_is_taken_as_is(self) -> None:
        # (9, 9) is FAST_UNSHARP_KERNEL -- the value that used to crash.
        assert self._run((9, 9)).shape == (32, 32)

    def test_both_forms_of_the_same_kernel_agree(self) -> None:
        assert np.array_equal(self._run(9), self._run((9, 9)))

    def test_the_detect_pipeline_defaults_pass_through(self) -> None:
        from yoto.detection import (
            _build_apriltag_params_fast,
            _build_apriltag_params_simple,
        )

        for base in (_build_apriltag_params_fast(), _build_apriltag_params_simple()):
            img = np.full((32, 32, 3), 128, dtype=np.uint8)
            assert preprocess_composite(img, base).shape == (32, 32)
