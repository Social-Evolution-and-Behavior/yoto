"""Execute the live GUI's JavaScript, rather than grepping it.

Every other test of ``app.js`` in this suite checks that a string appears
in the file, which cannot tell a wired-up control from a dead one: a
button whose handler was never attached passed the whole suite while
doing nothing in the browser.  These tests run the real ``app.js``
against a small DOM shim under node, so a control that does not issue the
request it is supposed to fails here.

Skipped when node is absent (CI installs it; a plain checkout may not
have it) — a skipped test is honest, a grep that always passes is not.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_STATIC = Path(__file__).resolve().parents[2] / "src" / "yoto" / "live" / "static"
_PROBE = Path(__file__).resolve().parents[1] / "js" / "dom_probe.js"

node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="node is not installed")


def _click(
    control: str, *, dialog: str = "ok", status: str = "idle", script: str = ""
) -> dict:
    """Load the page's script, click *control*, report what it did.

    *dialog* selects whether the desktop folder dialog is available, so
    the page's fallback can be exercised the way a headless server or a
    remote browser triggers it.
    """
    out = subprocess.run(
        [str(node), str(_PROBE), str(_STATIC), control, dialog, status, script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, f"probe failed: {out.stderr}"
    return json.loads(out.stdout)


def test_the_page_script_runs_without_error():
    # A throw at load leaves every listener after it unattached, which is
    # invisible to a string search and looks like one dead control.
    result = _click("browse-btn")
    assert result["loadError"] is None, result["loadError"]


def test_the_parameter_panel_actually_renders():
    # Guards the probe as much as the page: with an incomplete DOM shim
    # the row builder threw on its first row, and every "the script is
    # clean" result underneath it was worthless. The payload covers
    # every kind the server can report, plus an unrecognised tier.
    result = _click("browse-btn")
    assert result["errorLine"] in (None, ""), result["errorLine"]
    assert result["created"] > 10, (
        f"only {result['created']} elements rendered "
        f"({result['createdTags']}) — the panel build stopped early"
    )


def test_the_script_asks_for_no_element_the_page_lacks():
    # `getElementById` returns null for a typo'd or renamed id, and the
    # TypeError that follows kills everything after it.
    result = _click("browse-btn")
    assert result["missingIds"] == []


@pytest.mark.parametrize(
    ("control", "endpoint"),
    [
        ("browse-btn", "/api/folders"),
        ("rescan-btn", "/api/sources/rescan"),
        ("record-stop-btn", "/api/recording/stop"),
        ("folder-up", "/api/folders"),
        ("alert-rearm-btn", "/api/alert/rearm"),
        ("alert-save-btn", "/api/alert/save"),
        ("alert-load-btn", "/api/alert/load"),
        ("params-save-btn", "/api/params/save"),
        ("params-load-btn", "/api/params/load"),
        ("alert-clear-btn", "/api/alert/zones"),
        ("area-clear-btn", "/api/area/zone"),
        ("area-save-btn", "/api/area/save"),
        ("area-load-btn", "/api/area/load"),
    ],
)
def test_a_control_issues_the_request_it_promises(control, endpoint):
    result = _click(control)
    assert result["found"], f"#{control} is missing from index.html"
    assert result["listeners"] >= 1, f"#{control} has no click handler attached"
    assert result["clickError"] is None, result["clickError"]
    urls = [r["url"] for r in result["requests"]]
    assert any(
        u.startswith(endpoint) for u in urls
    ), f"#{control} issued {urls or 'no requests'}, expected {endpoint}"


def test_choosing_a_folder_asks_the_desktop_first():
    # The operator is usually sitting at the machine running yoto, and
    # its own file chooser is the one they already know how to use.
    result = _click("browse-btn")
    urls = [r["url"] for r in result["requests"]]
    assert urls and urls[0].startswith("/api/folders/dialog"), urls
    assert result["outputDir"] == "/chosen/by/dialog", result["outputDir"]


def test_without_a_desktop_the_page_lists_folders_itself():
    # Headless server, or a browser on another machine: the dialog is
    # refused and the page has to carry on rather than dead-end.
    result = _click("browse-btn", dialog="fail")
    urls = [r["url"] for r in result["requests"]]
    assert "/api/folders/dialog" in urls[0]
    assert any(u == "/api/folders" for u in urls), urls
    assert result["errorLine"] in (
        None,
        "",
    ), f"the fallback surfaced an error to the operator: {result['errorLine']!r}"


def test_a_rolling_recording_shows_how_long_it_has_been_going():
    # The operator needs the elapsed time without going to the Motif
    # interface, in a format they can read at a glance.
    result = _click("browse-btn", status="recording")
    assert "01:01:01" in (result["stillRecording"] or ""), result["stillRecording"]
    assert "/rec/000000.mp4" in result["stillRecording"]


def test_a_stopped_session_does_not_leave_a_frozen_frame_looking_live():
    # MJPEG keeps the last frame it received on screen, so a session that
    # ended — including one ended by stopping its recording — would show
    # a still image indistinguishable from a live one.
    result = _click("browse-btn", status="idle")
    assert result["videoIdleHidden"] is False, "no idle notice while stopped"


def test_the_panel_is_grouped_by_purpose_not_by_tier():
    # Tier is a cost model, not a meaning: grouping by it put the YOLO
    # thresholds next to the sharpening stages in one long list.
    result = _click("browse-btn")
    headings = result["paramHeadings"]

    assert any(h.startswith("Finding tags (YOLO)") for h in headings), headings
    assert any(h.startswith("Image enhancement") for h in headings), headings
    assert any(h.startswith("Position estimate") for h in headings), headings
    assert not any(h.startswith("Tier ") for h in headings), headings


def test_group_headings_keep_the_cost_of_changing_a_knob_visible():
    # Grouping by purpose must not lose the thing tiers were telling the
    # operator: a decoder knob costs a rebuild, a tier-3 one a restart.
    result = _click("browse-btn")
    by_name = {h.split(" — ")[0]: h for h in result["paramHeadings"]}

    assert "rebuilds decoder" in by_name["Reading tags (AprilTag)"]
    assert "restart required" in by_name["Needs a restart"]


def test_a_group_the_server_did_not_declare_is_still_rendered():
    # A group added in Python must not need matching JavaScript, and a
    # knob must never silently vanish from the panel.
    result = _click("browse-btn")
    assert any(
        h.startswith("Nowhere the server declared") for h in result["paramHeadings"]
    ), result["paramHeadings"]


def test_the_fullscreen_button_enlarges_the_video_not_the_whole_page():
    # The wrapper holds the stream and its overlay; fullscreening the
    # document instead would just blow up the control panel with it.
    result = _click("fullscreen-btn")
    assert result["clickError"] is None, result["clickError"]
    assert result["fullscreenId"] == "video-wrap", result["fullscreenId"]
    assert result["errorLine"] in (None, ""), result["errorLine"]


def test_going_fullscreen_asks_the_server_for_nothing():
    # It is a browser-side view change: detection must not notice, and a
    # stray request here would restart the stream.
    result = _click("fullscreen-btn")
    assert result["requests"] == [], result["requests"]


NEW_RECT = {"shape": "rect", "points": [[200, 100], [600, 300]]}
#: The alert zone the probe's server already has (see dom_probe.js).
HAD = {"shape": "rect", "points": [[10, 10], [20, 20]]}


def _puts(result, url):
    return [r for r in result["requests"] if r["url"] == url and r["method"] == "PUT"]


def test_zone_click_maps_to_full_resolution():
    # The video is shown at 400x200 but the frame is 1600x800: a click
    # must land on the full-resolution pixel the detector works in.
    result = _click("alert-draw-btn", script="zone")
    assert result["clickError"] is None, result["clickError"]
    puts = _puts(result, "/api/alert/zones")
    assert len(puts) == 1, result["requests"]
    # a new alert zone is added to the ones already there
    assert puts[0]["body"] == {"zones": [HAD, NEW_RECT]}


def test_zone_click_skips_the_fullscreen_letterbox():
    # Fullscreen shows the stream with object-fit: contain, so a wide
    # picture in a square box has bars above and below: clicks must be
    # measured from the picture, not from the element.
    result = _click("alert-draw-btn", script="zonefs")
    puts = _puts(result, "/api/alert/zones")
    assert len(puts) == 1, result["requests"]
    assert puts[0]["body"] == {"zones": [HAD, NEW_RECT]}


def test_the_tracking_area_is_drawn_on_its_own_route():
    result = _click("area-draw-btn", script="zone")
    assert result["clickError"] is None, result["clickError"]
    assert _puts(result, "/api/alert/zones") == []
    puts = _puts(result, "/api/area/zone")
    assert len(puts) == 1, result["requests"]
    assert puts[0]["body"] == {"zone": NEW_RECT}


def test_each_alert_zone_has_its_own_delete_button():
    result = _click("", script="zonedel")
    assert result["delFound"], "no × button for alert zone 0"
    dels = [r for r in result["requests"] if r["method"] == "DELETE"]
    assert [r["url"] for r in dels] == ["/api/alert/zones/0"]


def test_hovering_a_zone_row_highlights_it_on_the_view():
    result = _click("", script="zonehover")
    views = _puts(result, "/api/view")
    assert [v["body"] for v in views] == [
        {"highlight_zone": 0},
        {"highlight_zone": None},
    ]


def test_a_camera_started_by_the_hub_hides_the_camera_panel():
    hub = _click("", status="hub")
    assert hub["cameraPanelHidden"] is True
    assert "CAM7" in hub["title"]
    alone = _click("")
    assert alone["cameraPanelHidden"] is False


def test_the_overlay_starts_with_tag_ids_only():
    html = (_STATIC / "index.html").read_text()
    for box, on in (
        ("overlay-ids", True),
        ("overlay-yolo", False),
        ("overlay-quads", False),
    ):
        tag = re.search(rf'<input[^>]*id="{box}"[^>]*>', html).group(0)
        assert ("checked" in tag) is on, tag


def test_the_page_has_a_small_yoto_logo():
    html = (_STATIC / "index.html").read_text()
    assert re.search(r'<img[^>]*id="logo"[^>]*src="/logo.png"', html)


def test_save_without_a_path_asks_for_one_instead_of_requesting():
    # No desktop for a dialog and nothing typed: nothing to save to.
    result = _click("alert-save-btn", dialog="fail", script="nopath")
    assert [r["url"] for r in result["requests"]] == ["/api/files/dialog"]
    assert "path" in result["errorLine"], result["errorLine"]


def test_save_opens_the_desktop_dialog_and_saves_where_it_says():
    for control, endpoint in (
        ("alert-save-btn", "/api/alert/save"),
        ("params-save-btn", "/api/params/save"),
        ("params-load-btn", "/api/params/load"),
    ):
        result = _click(control)
        urls = [r["url"] for r in result["requests"]]
        assert urls[:2] == ["/api/files/dialog", endpoint], urls
        assert result["requests"][0]["body"]["mode"] == (
            "save" if "save" in control else "open"
        )
        assert result["requests"][1]["body"] == {"path": "/chosen/file.json"}


def test_without_a_desktop_save_uses_the_typed_path():
    result = _click("alert-save-btn", dialog="fail")
    saves = [r for r in result["requests"] if r["url"] == "/api/alert/save"]
    assert saves and saves[0]["body"] == {"path": "/tmp/zone.json"}


def test_an_ellipse_is_drawn_from_four_edge_clicks_shown_on_the_image():
    result = _click("alert-draw-btn", script="ellipse")
    assert result["overlay"].count("<circle") == 4, result["overlay"]
    assert "Finish shape" in result["hint"], result["hint"]
    puts = _puts(result, "/api/alert/zones")
    assert puts, result["requests"]
    zone = puts[0]["body"]["zones"][-1]
    assert zone["shape"] == "ellipse" and len(zone["points"]) == 4


def test_the_tag_family_is_a_menu_that_submits_the_choice():
    result = _click("browse-btn", script="family")
    assert result["menuValue"] == "tag36ARTag"
    assert result["menuOptions"] == ["tag36ARTag", "tag25h9"]
    puts = [r for r in result["requests"] if r["method"] == "PUT"]
    assert puts and puts[0]["url"] == "/api/params", result["requests"]
    assert puts[0]["body"] == {"tag_family": "tag25h9"}


def test_params_file_buttons_ask_for_a_path_first():
    for control in ("params-save-btn", "params-load-btn"):
        result = _click(control, dialog="fail", script="nopath")
        urls = [r["url"] for r in result["requests"]]
        assert urls == ["/api/files/dialog"], urls
        assert "path" in result["errorLine"], result["errorLine"]


def test_classifier_and_tags_render():
    result = _click("browse-btn", status="tags")
    assert result["loadError"] is None
    assert result["clfLine"].startswith("Classifier: 99.8% same, 0.13% other (n 2000)")
    assert result["tagsSeen"] == "Tags seen: 26 / 40"
    assert "12, 30" in result["tagsMissing"]


def test_classifier_and_tags_hidden_without_them():
    result = _click("browse-btn")
    assert result["clfHidden"] is True


def test_remove_admitted_button_posts():
    result = _click("browse-btn", status="tags", script="admitted")
    assert result["removeFound"] is True
    posts = [r for r in result["requests"] if r["method"] == "POST"]
    assert posts and posts[0]["url"] == "/api/track/admitted/remove"
    assert posts[0]["body"] == {"tag_id": 126}


def test_clearing_number_of_tags_sends_null():
    result = _click("browse-btn", script="clearnb")
    assert result["nbFound"] is True
    puts = [r for r in result["requests"] if r["method"] == "PUT"]
    assert puts and puts[0]["body"] == {"nb_tags": None}
