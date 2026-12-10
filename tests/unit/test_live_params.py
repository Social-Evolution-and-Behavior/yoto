"""Tests for the live-adjustable detection parameters."""

from __future__ import annotations

import pytest

from yoto.exceptions import ParamsLockedError, ParamValidationError
from yoto.live.params import LiveParams


def _params(**kw):
    base = dict(
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )
    base.update(kw)
    return LiveParams({"decimate": 1.5, "blur": 0.2, "use_unsharp": True}, **base)


def test_snapshot_is_isolated_from_later_mutation():
    p = _params()
    snap = p.snapshot()
    p.update({"conf": 0.9})
    p.update({"use_unsharp": False})
    # A snapshot is what the detect function walks for a whole frame; a
    # concurrent edit must not change it underneath.
    assert snap.conf == 0.1
    assert snap.apriltag_params["use_unsharp"] is True


def test_update_applies_tier1_and_reports_no_rebuild():
    p = _params()
    assert p.update({"conf": 0.25}) is False
    assert p.snapshot().conf == 0.25


def test_update_reports_rebuild_for_a_tier2_key():
    p = _params()
    assert p.update({"decimate": 2.0}) is True
    assert p.snapshot().apriltag_params["decimate"] == 2.0


def test_update_rejects_out_of_range_without_partial_application():
    p = _params()
    with pytest.raises(ParamValidationError, match="conf"):
        p.update({"iou": 0.5, "conf": 99.0})
    # Neither key may land: a partial application would leave the session
    # running a combination the user never asked for.
    assert p.snapshot().conf == 0.1
    assert p.snapshot().iou == 0.4


def test_update_rejects_a_boolean_for_a_numeric_parameter():
    p = _params()
    # ``bool`` is a subclass of ``int``: ``float(True)`` is an in-range
    # 1.0, so a client sending ``true`` for ``conf`` would max the
    # threshold and stop all detection while reporting success.
    with pytest.raises(ParamValidationError, match="conf"):
        p.update({"conf": True})
    assert p.snapshot().conf == 0.1
    with pytest.raises(ParamValidationError, match="decimate"):
        p.update({"decimate": False})
    assert p.snapshot().apriltag_params["decimate"] == 1.5
    # A real bool for a bool-kinded knob still works.
    p.update({"use_unsharp": False})
    assert p.snapshot().apriltag_params["use_unsharp"] is False


def test_update_rejects_unknown_key():
    p = _params()
    with pytest.raises(ParamValidationError, match="nonsense"):
        p.update({"nonsense": 1})


def test_update_rejects_tier3_key_with_a_restart_message():
    p = _params()
    with pytest.raises(ParamValidationError, match="restart"):
        p.update({"yolo_weights": "/tmp/other.pt"})


def test_tag_family_change_rebuilds_and_moves_a_default_id_ceiling():
    p = _params(max_tag_id=239)
    assert p.update({"tag_family": "tag36h11"}, frame=12) is True
    assert p.tag_family == "tag36h11"
    assert p.snapshot().max_tag_id == 999
    log = p.change_log()
    assert {
        "frame": 12,
        "knob": "tag_family",
        "old": "tag36ARTag",
        "new": "tag36h11",
    } in log
    assert {"frame": 12, "knob": "max_tag_id", "old": 239, "new": 999} in log
    assert p.changed_midrun is True
    p.update({"tag_family": "tag36ARTag"})
    assert p.snapshot().max_tag_id == 239


def test_tag_family_change_keeps_a_chosen_id_ceiling():
    p = _params(max_tag_id=237)
    p.update({"tag_family": "tag25h9"})
    assert p.snapshot().max_tag_id == 237


def test_tag_family_must_be_a_known_family():
    p = _params()
    with pytest.raises(ParamValidationError, match="tag36h11"):
        p.update({"tag_family": "tag36h12"})
    assert p.tag_family == "tag36ARTag"


def test_tag_family_is_reported_as_a_menu_and_locks_with_the_rest():
    from yoto.constants import APRILTAG_FAMILIES

    p = _params()
    d = p.describe()["params"]["tag_family"]
    assert d["choices"] == list(APRILTAG_FAMILIES)
    assert d["editable"] is True and d["value"] == "tag36ARTag"
    p.lock()
    assert p.describe()["params"]["tag_family"]["editable"] is False
    with pytest.raises(ParamsLockedError):
        p.update({"tag_family": "tag25h9"})


def test_every_listed_family_builds_in_the_installed_decoder():
    apriltag = pytest.importorskip("apriltag")
    from yoto.constants import APRILTAG_FAMILIES

    for family in APRILTAG_FAMILIES:
        apriltag.apriltag(family)


def test_locked_params_refuse_updates():
    p = _params()
    p.lock()
    with pytest.raises(ParamsLockedError):
        p.update({"conf": 0.5})
    assert p.snapshot().conf == 0.1


def test_unlock_requires_acknowledgement():
    p = _params()
    p.lock()
    with pytest.raises(ParamsLockedError):
        p.unlock(acknowledged=False)
    p.unlock(acknowledged=True)
    p.update({"conf": 0.5})
    assert p.snapshot().conf == 0.5


def test_change_log_records_frame_knob_old_and_new():
    p = _params()
    p.update({"conf": 0.5}, frame=1234)
    entry = p.change_log()[0]
    assert entry == {"frame": 1234, "knob": "conf", "old": 0.1, "new": 0.5}


def test_changed_midrun_only_set_when_a_frame_is_given():
    # No frame means "no session is running", so the change cannot make any
    # written data non-uniform.
    p = _params()
    p.update({"conf": 0.2})
    assert p.changed_midrun is False
    p.update({"conf": 0.3}, frame=10)
    assert p.changed_midrun is True


def test_describe_reports_tier_range_and_editability():
    p = _params()
    d = p.describe()
    assert d["locked"] is False
    assert d["params"]["conf"]["tier"] == 1
    assert d["params"]["decimate"]["tier"] == 2
    assert d["params"]["yolo_weights"]["tier"] == 3
    # Tier 3 is never editable
    assert d["params"]["yolo_weights"]["editable"] is False
    # Tier 1 and Tier 2 are editable while unlocked
    assert d["params"]["conf"]["editable"] is True
    assert d["params"]["decimate"]["editable"] is True
    # Concrete bounds, not self-referential
    assert d["params"]["conf"]["range"] == [0.0, 1.0]


def test_describe_marks_everything_uneditable_while_locked():
    p = _params()
    p.lock()
    d = p.describe()
    assert all(not v["editable"] for v in d["params"].values())


def test_validation_happens_inside_the_critical_section():
    """Verify that validation runs inside the lock.

    The lock must cover check -> validate -> mutate as one atomic block.
    If validation ran outside it, a concurrent lock() could land in the gap
    and a change would be applied after the knobs were locked. This test
    verifies that _validate is called while self._lock is held.
    """
    p = _params()
    observed = []
    original = p._validate

    def spy(changes):
        observed.append(p._lock.locked())
        return original(changes)

    p._validate = spy
    p.update({"conf": 0.3})
    assert observed == [True], "validation ran outside the lock"


def test_even_adapt_block_is_rejected():
    p = _params()
    with pytest.raises(ParamValidationError, match="adapt_block.*odd"):
        p.update({"adapt_block": 20})
    assert p.snapshot().apriltag_params.get("adapt_block") is None


def test_odd_adapt_block_is_accepted():
    p = _params()
    p.update({"adapt_block": 21})
    assert p.snapshot().apriltag_params["adapt_block"] == 21


def test_even_kernel_size_is_rejected():
    p = _params()
    with pytest.raises(ParamValidationError, match="kernel_size.*odd"):
        p.update({"kernel_size": 10})


def test_odd_kernel_size_is_accepted():
    p = _params()
    p.update({"kernel_size": 11})
    assert p.snapshot().apriltag_params["kernel_size"] == 11


def test_even_median_ksize_is_rejected():
    p = _params()
    with pytest.raises(ParamValidationError, match="median_ksize.*odd"):
        p.update({"median_ksize": 4})


def test_odd_median_ksize_is_accepted():
    p = _params()
    p.update({"median_ksize": 5})
    assert p.snapshot().apriltag_params["median_ksize"] == 5


def test_release_unlocks_and_unlock_still_requires_acknowledgement():
    p = _params()
    p.lock()
    p.release()
    assert p.locked is False
    # release() is not the user-facing override: unlock() must still
    # reject an unacknowledged call, even after a release().
    p.lock()
    with pytest.raises(ParamsLockedError):
        p.unlock(False)
    assert p.locked is True


def test_release_is_idempotent_and_safe_when_never_locked():
    p = _params()
    p.release()
    assert p.locked is False


def test_begin_session_clears_changed_midrun_and_the_change_log():
    p = _params()
    p.update({"conf": 0.5}, frame=3)
    assert p.changed_midrun is True
    assert p.change_log()

    p.begin_session()

    assert p.changed_midrun is False
    assert p.change_log() == []


def test_describe_survives_json_dumps_when_the_offset_filter_is_off():
    import json
    import math

    p = _params(max_offset_ratio=float("inf"))
    described = p.describe()
    assert described["params"]["max_offset_ratio"]["value"] is None

    # Must round-trip through plain json, not merely avoid a Python
    # exception — json.dumps(float("inf")) succeeds but emits the bare,
    # non-standard token `Infinity`, which is not valid JSON.
    dumped = json.dumps(described)
    assert "Infinity" not in dumped
    round_tripped = json.loads(dumped)
    assert round_tripped["params"]["max_offset_ratio"]["value"] is None

    # A finite value is untouched.
    assert math.isfinite(p.snapshot().max_offset_ratio) is False  # storage kept inf


def test_the_three_stage_choices_are_live_and_checked():
    """The `ir` preset sets all three, so they have to be settable.

    A misspelt stage name must be refused rather than reaching the
    enhancement chain, which falls back to a default on anything it does
    not recognise — the value would appear to have been accepted while
    changing nothing.
    """
    from yoto.exceptions import ParamValidationError
    from yoto.live.params import PARAM_SPEC, LiveParams

    for name in ("contrast_method", "tone_map", "upscale_interp"):
        spec = PARAM_SPEC[name]
        assert spec.tier == 1, f"{name} would need a restart"
        assert spec.choices, f"{name} accepts anything"

    params = LiveParams(
        {"contrast_method": "simple", "tone_map": "none", "upscale_interp": "lanczos"},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )
    assert params.update({"tone_map": "sqrt"}) is False, "tier 1 needs no rebuild"
    assert params.snapshot().apriltag_params["tone_map"] == "sqrt"

    for bad in ("SQRT", "gamma", "", None, 2):
        with pytest.raises(ParamValidationError, match="must be one of"):
            params.update({"tone_map": bad})
    assert params.snapshot().apriltag_params["tone_map"] == "sqrt"


def test_the_choices_match_what_the_code_actually_accepts():
    """A choice the enhancement chain silently ignores is a trap.

    Each listed value must appear in the branch that consumes it, so a
    renamed stage cannot leave a dead option in the menu.
    """
    import inspect

    from yoto import detection
    from yoto.image_processing import tone_map, upscale
    from yoto.live.params import PARAM_SPEC

    contrast_src = inspect.getsource(detection)
    for value in PARAM_SPEC["contrast_method"].choices or ():
        assert (
            f'contrast_method == "{value}"' in contrast_src or value == "simple"
        ), f"contrast_method {value!r} matches no branch"

    tone_src = inspect.getsource(tone_map)
    for value in PARAM_SPEC["tone_map"].choices or ():
        assert f'"{value}"' in tone_src, f"tone_map {value!r} matches no branch"

    upscale_src = inspect.getsource(upscale)
    for value in PARAM_SPEC["upscale_interp"].choices or ():
        assert f'"{value}"' in upscale_src, f"upscale_interp {value!r} is not a key"


def test_default_mode_covers_every_key_a_preset_can_set():
    """Otherwise "back to default" is a half-reset presented as a whole one.

    The shipped pipeline only mentions ten of these keys, so a default
    built from it alone would leave a preset's other values in place —
    after `ir`, tone_map would still be sqrt and upscale still 1.5.
    """
    from yoto.apriltag_presets import list_builtin_presets, load_preset
    from yoto.live.params import _SCALARS, PARAM_SPEC, TRACK_KEYS, builtin_defaults

    defaults = builtin_defaults()
    resettable = {
        name
        for name, spec in PARAM_SPEC.items()
        if spec.tier != 3 and name not in _SCALARS and name not in TRACK_KEYS
        # The family is the experiment's tags, not a lighting setting.
        and name != "tag_family"
    }
    assert set(defaults) == resettable

    for preset_name in list_builtin_presets():
        keys = {k for k in load_preset(preset_name) if not k.startswith("_")}
        missing = keys - set(defaults) - _SCALARS
        assert not missing, f"{preset_name} sets {missing}, which default leaves alone"


def test_default_mode_leaves_the_experiment_settings_alone():
    # A lighting mode is not a reason to move the YOLO thresholds or the
    # tag ceiling, and no preset touches them either.
    from yoto.live.params import builtin_defaults

    defaults = builtin_defaults()
    for name in ("conf", "iou", "pad_ratio", "max_tag_id", "silence_ids"):
        assert name not in defaults, f"default mode would reset {name}"


def test_every_default_matches_what_the_code_does_without_it():
    """The declared default has to be the value the chain actually uses.

    Sourced either from the shipped pipeline or from the ``.get(key,
    fallback)`` in the consuming code, so a changed fallback shows up
    here rather than as a "default" that quietly is not one.
    """
    import inspect
    import re

    from yoto import detection
    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.params import builtin_defaults

    src = inspect.getsource(detection)
    fallbacks = {}
    for match in re.finditer(
        r'apriltag_params\.get\(\s*"([a-z0-9_]+)"\s*,\s*([^),\n]+?)\s*\)', src
    ):
        fallbacks.setdefault(match.group(1), match.group(2).strip())

    shipped = _build_apriltag_params_simple()
    for name, value in builtin_defaults().items():
        if name in shipped:
            expected = shipped[name]
            if isinstance(expected, (tuple, list)):
                expected = expected[0]
            assert value == expected, f"{name}: {value!r} != shipped {expected!r}"
            continue
        raw = fallbacks.get(name)
        if raw is None:
            continue  # consumed somewhere other than a plain .get
        literal = {"True": True, "False": False}.get(raw)
        if literal is None:
            try:
                literal = eval(raw, {"__builtins__": {}}, {})  # noqa: S307
            except Exception:
                continue  # a named constant; covered by the shipped branch
        assert value == literal, f"{name}: declared {value!r}, code uses {literal!r}"


def test_the_track_knobs_are_tier_one_and_live_editable():
    from yoto.live.params import PARAM_SPEC, TRACK_KEYS

    assert TRACK_KEYS == {
        "track_horizon_s",
        "track_max_speed",
        "track_fill",
        "no_interpolation",
        "nb_tags",
        "clf_reads",
        "clf_veto",
        "clf_min_conf",
    }
    for name in TRACK_KEYS:
        assert PARAM_SPEC[name].tier == 1, f"{name} would need a restart"


def _params_with_tracking():
    from yoto.live.params import LiveParams

    return LiveParams(
        {},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )


def test_track_config_starts_at_the_defaults_and_follows_edits():
    from yoto.live.track import TRACK_DEFAULTS

    params = _params_with_tracking()
    assert params.track_config() == TRACK_DEFAULTS

    assert params.update({"track_horizon_s": 1.25}) is False, "tier 1: no rebuild"
    assert params.track_config().horizon_s == 1.25
    assert params.track_config().max_speed == TRACK_DEFAULTS.max_speed


def test_a_track_knob_never_reaches_the_apriltag_detector():
    # The apriltag_params dict is handed straight to the C detector,
    # which has no such parameter.
    params = _params_with_tracking()
    params.update({"track_max_speed": 250.0})

    assert "track_max_speed" not in params.snapshot().apriltag_params


def test_track_knobs_are_range_checked_and_typed():
    import pytest

    from yoto.exceptions import ParamValidationError

    params = _params_with_tracking()

    with pytest.raises(ParamValidationError, match="must be <="):
        params.update({"track_horizon_s": 10.0})
    with pytest.raises(ParamValidationError, match="must be >="):
        params.update({"nb_tags": 0})
    with pytest.raises(ParamValidationError, match="must be <="):
        params.update({"clf_min_conf": 1.5})
    with pytest.raises(ParamValidationError, match="must be true or false"):
        params.update({"track_fill": "yes"})

    # Nothing was applied.
    from yoto.live.track import TRACK_DEFAULTS

    assert params.track_config() == TRACK_DEFAULTS


def test_track_knobs_are_described_to_the_browser_and_logged_when_changed():
    params = _params_with_tracking()
    described = params.describe()["params"]
    assert described["track_fill"]["kind"] == "bool"
    assert described["clf_min_conf"]["range"] == [0.0, 1.0]
    assert described["clf_min_conf"]["editable"] is True

    params.update({"nb_tags": 40}, frame=42)
    assert params.changed_midrun is True
    assert {"frame": 42, "knob": "nb_tags", "old": None, "new": 40} in (
        params.change_log()
    )


def test_a_lighting_preset_does_not_reset_the_tracker():
    # builtin_defaults is the inverse of applying a lighting preset, and
    # how long a tag may be extrapolated is not part of a lighting mode.
    from yoto.live.params import TRACK_KEYS, builtin_defaults

    assert not (set(builtin_defaults()) & TRACK_KEYS)


def test_no_yolo_is_a_live_knob_and_never_reaches_the_decoder():
    # It is an experiment setting, like the YOLO thresholds — not a
    # lighting stage and not an AprilTag decoder parameter.
    from yoto.live.params import _SCALARS, PARAM_SPEC, TRACK_KEYS, builtin_defaults

    assert PARAM_SPEC["no_yolo"].tier == 1, "flipping it must not need a restart"
    assert PARAM_SPEC["no_yolo"].kind is bool
    assert "no_yolo" in _SCALARS
    assert "no_yolo" not in TRACK_KEYS
    assert "no_yolo" not in builtin_defaults(), "not part of a lighting mode"

    params = _params_with_tracking()
    assert params.snapshot().no_yolo is False
    assert params.update({"no_yolo": True}) is False, "tier 1 needs no rebuild"
    assert params.snapshot().no_yolo is True
    assert "no_yolo" not in params.snapshot().apriltag_params


def test_switching_yolo_back_on_loads_the_weights_off_the_detection_thread():
    # Loading weights takes seconds. snapshot() runs once per frame on
    # the detection thread through LiveParams' lock, so the load must
    # happen before that lock is taken, not inside it.
    calls: list[str] = []

    params = _params_with_tracking()
    params.update({"no_yolo": True})
    params.on_enable_yolo = lambda: calls.append("loaded")

    # Turning YOLO *off* needs no weights.
    params.update({"no_yolo": True})
    assert calls == []

    # Turning it back on does.
    params.update({"no_yolo": False})
    assert calls == ["loaded"]
    assert params.snapshot().no_yolo is False

    # Already on: nothing more to load.
    params.update({"no_yolo": False})
    assert calls == ["loaded"]


def test_a_locked_session_does_not_load_weights_for_a_refused_edit():
    import pytest

    from yoto.exceptions import ParamsLockedError

    calls: list[str] = []
    params = _params_with_tracking()
    params.update({"no_yolo": True})
    params.on_enable_yolo = lambda: calls.append("loaded")
    params.lock()

    with pytest.raises(ParamsLockedError):
        params.update({"no_yolo": False})

    assert calls == [], "a rejected edit must not pay for a model load"
    assert params.snapshot().no_yolo is True


def test_no_interpolation_is_one_checkbox_for_the_whole_estimate():
    # It exists because turning the estimate off otherwise meant
    # track_fill false AND track_horizon_s zero, in two different
    # widgets — a thing to get wrong rather than a thing to decide.
    from yoto.live.params import GROUP_TRACK, TRACK_KEYS, PARAM_SPEC

    spec = PARAM_SPEC["no_interpolation"]
    assert spec.tier == 1, "flipping it mid-run must not need a restart"
    assert spec.kind is bool, "it has to render as a checkbox"
    assert spec.group == GROUP_TRACK
    assert "no_interpolation" in TRACK_KEYS

    params = _params_with_tracking()
    assert params.track_config().no_interpolation is False
    assert params.update({"no_interpolation": True}) is False, "tier 1"
    assert params.track_config().no_interpolation is True
    assert "no_interpolation" not in params.snapshot().apriltag_params


def test_an_unset_enhancement_knob_shows_the_value_it_runs_at():
    # The panel showed blank menus for tone_map and friends, which are
    # simply absent until a preset sets them.
    d = _params().describe()["params"]
    assert d["tone_map"]["value"] == "none"
    assert d["contrast_method"]["value"] == "simple"
    assert d["upscale"]["value"] == 1.0


def test_new_track_knobs_round_trip():
    params = _params_with_tracking()
    params.update(
        {"nb_tags": 40, "clf_reads": False, "clf_veto": False, "clf_min_conf": 0.6}
    )
    cfg = params.track_config()
    assert (cfg.nb_tags, cfg.clf_reads, cfg.clf_veto, cfg.clf_min_conf) == (
        40,
        False,
        False,
        0.6,
    )
    assert params.snapshot().clf_min_conf == 0.6
    values = params.values()
    assert values["nb_tags"] == 40 and values["clf_min_conf"] == 0.6
    params.update({"nb_tags": None})
    assert params.track_config().nb_tags is None


def test_old_track_keys_load_with_notes():
    params = _params_with_tracking()
    _rebuild, notes = params.load_values(
        {"track_window": 3, "track_fill_max_chain": 10, "conf": 0.3}
    )
    assert params.snapshot().conf == 0.3
    assert len(notes) == 2
    assert all("no longer used" in n for n in notes)


def test_clf_min_conf_default_from_checkpoint():
    from yoto.live.params import LiveParams

    params = LiveParams(
        {},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=999,
        silence_ids=None,
        tag_family="tag36h11",
        yolo_weights="/tmp/w.pt",
        clf_min_conf=0.509,
    )
    assert params.snapshot().clf_min_conf == 0.509
    assert params.track_config().clf_min_conf == 0.509
