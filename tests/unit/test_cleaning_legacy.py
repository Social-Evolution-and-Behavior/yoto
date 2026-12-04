"""The legacy clean is the v1.1.0 module, frozen."""

from __future__ import annotations

import numpy as np

import yoto.cleaning_legacy as legacy
from yoto.constants import ASS_TYPE_ORIGINAL, COL_ASS_TYPE, COL_CENTER_X


def test_tuning_values_are_frozen_in_the_module() -> None:
    # Read from the module itself, not yoto.constants, so a later change of
    # a default there cannot change legacy output.
    assert legacy.MIN_DETECTIONS_PER_ID == 100
    assert legacy.DEFAULT_TAG_SIZE_MULTIPLIER == 2.0
    assert legacy.DEFAULT_MAX_CONSECUTIVE_MISSES == 10
    assert legacy.DEFAULT_INTERPOLATION_LIMIT == 5
    assert legacy.DEFAULT_MAX_JUMP_DISTANCE == 100.0
    assert legacy.clean_tracking_data.__defaults__[0] == 100


def test_cleans_with_the_v110_signature(sample_tracking_sparse) -> None:
    cleaned, ids, metrics = legacy.clean_tracking_data(sample_tracking_sparse)
    assert list(ids) == [20]  # tag 10 has 50 < 100 detections
    assert (cleaned[(20, COL_ASS_TYPE)] == ASS_TYPE_ORIGINAL).all()
    assert np.isfinite(cleaned[(20, COL_CENTER_X)]).all()
    # v1.1.0 metrics: no id or occupancy keys
    assert "n_kept_ids" not in metrics
    assert metrics["total_samples"] == 200
