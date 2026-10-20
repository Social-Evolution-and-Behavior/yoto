"""Showing a name instead of a tag number in the live view."""

from __future__ import annotations

import numpy as np
import pytest

from yoto.exceptions import LiveSessionError
from yoto.live.names import load_names


def _write(tmp_path, text):
    path = tmp_path / "names.txt"
    path.write_text(text)
    return str(path)


def test_a_name_file_maps_ids_to_names(tmp_path):
    path = _write(tmp_path, "99 Lucie\n105 Alek\n")
    assert load_names(path) == {99: "Lucie", 105: "Alek"}


def test_comments_and_blank_lines_are_skipped(tmp_path):
    path = _write(tmp_path, "# who is who\n\n99 Lucie\n\n  \n105 Alek\n")
    assert load_names(path) == {99: "Lucie", 105: "Alek"}


def test_a_name_may_contain_spaces(tmp_path):
    # Only the first field is the ID, so the rest of the line is the name.
    path = _write(tmp_path, "42 Marie Curie\n")
    assert load_names(path) == {42: "Marie Curie"}


def test_a_line_without_a_name_says_which_line(tmp_path):
    # A silently dropped entry would show a bare number on a screen
    # people are watching, with nothing to explain why.
    path = _write(tmp_path, "99 Lucie\n105\n")
    with pytest.raises(LiveSessionError, match="names.txt:2"):
        load_names(path)


def test_a_non_numeric_id_says_which_line(tmp_path):
    path = _write(tmp_path, "ant99 Lucie\n")
    with pytest.raises(LiveSessionError, match="is not a tag ID"):
        load_names(path)


def test_an_empty_file_is_refused(tmp_path):
    path = _write(tmp_path, "# nothing but comments\n")
    with pytest.raises(LiveSessionError, match="No names"):
        load_names(path)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(LiveSessionError, match="Cannot read"):
        load_names(str(tmp_path / "absent.txt"))


def test_a_duplicate_id_warns_and_takes_the_last(tmp_path, caplog):
    path = _write(tmp_path, "99 Lucie\n99 Alek\n")
    with caplog.at_level("WARNING"):
        assert load_names(path) == {99: "Alek"}
    assert any("already named" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# The overlay honours them, and only on screen
# ---------------------------------------------------------------------------


def _overlay(names=None, tag_id=99):
    from yoto.detection import _draw_image_overlay

    rows = [{"tag_id": tag_id, "center_x": 30.0, "center_y": 30.0}]
    return _draw_image_overlay(
        np.zeros((60, 80, 3), np.uint8),
        np.zeros((0, 4), dtype=np.float64),
        rows,
        names=names,
    )


def test_the_overlay_draws_the_name_instead_of_the_number():
    assert not np.array_equal(_overlay(), _overlay({99: "Lucie"}))


def test_a_tag_with_no_name_keeps_its_number():
    # A partial name file must leave the rest of the colony legible.
    assert np.array_equal(_overlay(tag_id=7), _overlay({99: "Lucie"}, tag_id=7))


def test_naming_does_not_touch_the_rows_it_was_given():
    # Display only: the pickle is written from these same rows.
    from yoto.detection import _draw_image_overlay

    rows = [{"tag_id": 99, "center_x": 30.0, "center_y": 30.0}]
    _draw_image_overlay(
        np.zeros((60, 80, 3), np.uint8),
        np.zeros((0, 4), dtype=np.float64),
        rows,
        names={99: "Lucie"},
    )
    assert rows == [{"tag_id": 99, "center_x": 30.0, "center_y": 30.0}]


# ---------------------------------------------------------------------------
# The mode's own defaults
# ---------------------------------------------------------------------------


def test_the_flag_is_not_in_the_help():
    # Undocumented on purpose: a demo mode, not an experiment setting.
    import io
    import contextlib

    from yoto import cli

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["live", "--help"])
    assert "sciencesaturday" not in buf.getvalue()


def test_the_flag_still_parses_even_though_it_is_hidden():
    from yoto import cli

    args = cli.build_parser().parse_args(["live", "0", "--sciencesaturday", "n.txt"])
    assert args.sciencesaturday == "n.txt"


def test_the_mode_turns_off_yolo_and_the_position_estimate(tmp_path, monkeypatch):
    # "Only what was actually read this frame": no YOLO crops, no gap
    # filling, and a zero horizon so nothing is extrapolated.
    from yoto import cli
    from yoto.live import manager as manager_mod

    path = _write(tmp_path, "99 Lucie\n")
    seen: dict[str, object] = {}

    def _capture(args, spec, **kw):
        seen["no_yolo"] = args.no_yolo
        seen["no_interpolation"] = args.no_interpolation
        seen["params"] = cli._build_live_params(args)
        raise SystemExit(0)

    # Imported inside _run_live, so it has to be patched on its own
    # module rather than on cli.
    monkeypatch.setattr(manager_mod, "run_session", _capture)

    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--serve",
            "False",
            "--save-tracking",
            "False",
            "--sciencesaturday",
            path,
        ]
    )
    with pytest.raises(SystemExit):
        args.func(args)

    assert seen["no_yolo"] is True
    assert seen["no_interpolation"] is True
    snap = seen["params"]
    assert snap.snapshot().no_yolo is True
    # One switch, not track_fill plus a zero horizon.
    assert snap.track_config().no_interpolation is True


def test_the_mode_leaves_the_knobs_editable_from_the_browser(tmp_path):
    # A starting point, not a cage: the operator can put YOLO back on
    # mid-demo without restarting.
    from yoto.live.params import PARAM_SPEC

    assert PARAM_SPEC["no_yolo"].tier == 1
    assert PARAM_SPEC["track_fill"].tier == 1
    assert PARAM_SPEC["track_horizon_s"].tier == 1
