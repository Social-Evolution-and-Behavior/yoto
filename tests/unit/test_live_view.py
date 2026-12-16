"""Tests for the browser view sink."""

from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from yoto.constants import COL_CENTER_X, COL_CENTER_Y, CORNER_COLS
from yoto.live.sinks import FrameResult
from yoto.live.sources import LiveFrame
from yoto.live.view import ViewSink


def _frame(n: int = 0, value: int = 10) -> LiveFrame:
    return LiveFrame(np.full((40, 60, 3), value, np.uint8), n, float(n))


def _result(n: int = 0) -> FrameResult:
    return FrameResult(n, float(n), [], [])


def _detection_row(tag_id: int, cx: float, cy: float, half: float = 10.0) -> dict:
    """A detection row with a square quad centred on ``(cx, cy)``."""
    corners = [
        (cx - half, cy + half),  # lb
        (cx + half, cy + half),  # rb
        (cx + half, cy - half),  # rt
        (cx - half, cy - half),  # lt
    ]
    row: dict = {"tag_id": tag_id, COL_CENTER_X: cx, COL_CENTER_Y: cy}
    flat = [v for pt in corners for v in pt]
    for col, value in zip(CORNER_COLS, flat):
        row[col] = value
    return row


def test_no_subscribers_retains_nothing():
    view = ViewSink()
    view.handle_frame(_frame(1), _result(1))
    # Nothing held: an unwatched session must not pay for the view.
    assert view.last_frame_number is None


def test_subscriber_causes_retention():
    view = ViewSink()
    with view.subscribe():
        assert view.subscribers == 1
        view.handle_frame(_frame(7), _result(7))
        assert view.last_frame_number == 7
    assert view.subscribers == 0


def test_retained_frame_is_a_copy():
    # MotifSource reads with copy=False, so under --bayer none the array IS
    # the driver buffer and gets overwritten. Retaining a reference would
    # show the browser torn frames.
    view = ViewSink()
    frame = _frame(1, value=10)
    with view.subscribe():
        view.handle_frame(frame, _result(1))
        frame.image[:] = 200  # simulate the driver reusing the buffer
        encoded = next(view.jpeg_frames())
    decoded = cv2.imdecode(
        np.frombuffer(encoded.split(b"\r\n\r\n", 1)[1], np.uint8), cv2.IMREAD_COLOR
    )
    # The retained copy still holds the original value, not 200.
    assert int(decoded.mean()) < 100


def test_unsubscribing_drops_retention():
    view = ViewSink()
    with view.subscribe():
        view.handle_frame(_frame(3), _result(3))
        assert view.last_frame_number == 3
    view.handle_frame(_frame(4), _result(4))
    # After the last subscriber leaves, new frames are ignored again — and
    # the number goes with the pixels, so last_frame_number can never name
    # a frame that is no longer retained.
    assert view.last_frame_number is None
    assert view._latest is None


def test_jpeg_frames_yields_multipart_chunks():
    view = ViewSink(max_fps=1000.0)
    with view.subscribe():
        view.handle_frame(_frame(1), _result(1))
        chunk = next(view.jpeg_frames())
    assert chunk.startswith(b"--")
    assert b"Content-Type: image/jpeg" in chunk
    assert b"\xff\xd8" in chunk  # JPEG SOI


def test_scale_reduces_the_encoded_image():
    view = ViewSink(scale=1, max_fps=1000.0)
    with view.subscribe():
        view.handle_frame(_frame(1), _result(1))
        full = next(view.jpeg_frames())
    view.scale = 4
    with view.subscribe():
        view.handle_frame(_frame(2), _result(2))
        small = next(view.jpeg_frames())

    def dims(chunk):
        img = cv2.imdecode(
            np.frombuffer(chunk.split(b"\r\n\r\n", 1)[1], np.uint8),
            cv2.IMREAD_COLOR,
        )
        return img.shape[:2]

    assert dims(small)[0] < dims(full)[0]


def test_snapshot_is_full_resolution_png_even_with_no_subscribers():
    view = ViewSink(scale=4)
    result = {}

    def take():
        result["png"] = view.snapshot_png(timeout=5.0)

    worker = threading.Thread(target=take)
    worker.start()
    # The snapshot sets a one-shot retain, so the very next frame is kept
    # even though nobody is watching the stream.
    for _ in range(50):
        view.handle_frame(_frame(9), _result(9))
        if "png" in result:
            break
    worker.join(timeout=5.0)

    png = result["png"]
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (40, 60)  # native size, not divided by scale
    # The one-shot flag must clear, or we would retain forever.
    assert view.subscribers == 0


def test_snapshot_times_out_when_no_frames_arrive():
    view = ViewSink()
    with pytest.raises(TimeoutError):
        view.snapshot_png(timeout=0.05)


def test_encode_failure_is_counted_not_raised(monkeypatch):
    view = ViewSink(max_fps=1000.0)

    def boom(*a, **k):
        raise RuntimeError("encoder down")

    monkeypatch.setattr(cv2, "imencode", boom)
    with view.subscribe():
        view.handle_frame(_frame(1), _result(1))
        with pytest.raises(StopIteration):
            next(iter(view.jpeg_frames()))
    assert view.encode_errors >= 1


def _run_concurrent_snapshots():
    """Two overlapping snapshot_png calls plus a feed loop.

    Returns (view, results, errors) after both snapshot callers have
    returned, so callers can make assertions on the shared state.
    """
    view = ViewSink()
    results: dict[int, bytes] = {}
    errors: list[BaseException] = []
    stop = threading.Event()

    def take(key: int) -> None:
        try:
            results[key] = view.snapshot_png(timeout=5.0)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def feed() -> None:
        n = 0
        while not stop.is_set():
            view.handle_frame(_frame(n), _result(n))
            n += 1

    feeder = threading.Thread(target=feed)
    workers = [threading.Thread(target=take, args=(i,)) for i in range(2)]
    feeder.start()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5.0)
    stop.set()
    feeder.join(timeout=5.0)
    return view, results, errors


def test_concurrent_snapshots_do_not_break_each_other():
    # A double-clicked browser snapshot button: the first caller's finally
    # block must not cancel the second caller's still-pending wait.
    view, results, errors = _run_concurrent_snapshots()
    assert not errors
    assert len(results) == 2
    for png in results.values():
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_concurrent_snapshots_release_retention_once_both_finish():
    # Once every snapshot waiter (not just every subscriber) is gone, the
    # zero-cost-when-unwatched property must hold again.
    view, results, _errors = _run_concurrent_snapshots()
    assert len(results) == 2
    assert view.subscribers == 0
    assert view.last_frame_number is None


def test_handle_is_a_noop_that_never_raises():
    view = ViewSink()
    view.handle(_result(1))  # detections are reported via on_status, not here
    view.close()


def _decode_chunk(chunk: bytes) -> np.ndarray:
    return cv2.imdecode(
        np.frombuffer(chunk.split(b"\r\n\r\n", 1)[1], np.uint8), cv2.IMREAD_COLOR
    )


def _blank_frame(n: int, height: int = 200, width: int = 300) -> LiveFrame:
    return LiveFrame(np.zeros((height, width, 3), np.uint8), n, float(n))


def _is_background(patch: np.ndarray) -> bool:
    return bool((patch == 0).all())


def test_stream_overlay_geometry_at_scale_one():
    # No resize: drawn marks must land exactly at the row's own coordinates.
    view = ViewSink(scale=1, max_fps=1000.0)
    row = _detection_row(tag_id=1, cx=150.0, cy=100.0, half=20.0)
    result = FrameResult(1, 1.0, [row], [])
    with view.subscribe():
        view.handle_frame(_blank_frame(1), result)
        chunk = next(view.jpeg_frames())
    img = _decode_chunk(chunk)
    assert img.shape[:2] == (200, 300)
    near_center = img[95:106, 145:156]
    far_region = img[5:16, 5:16]
    assert not _is_background(near_center)
    assert _is_background(far_region)


def test_stream_overlay_geometry_at_scale_two():
    # Coordinates must be divided by the same factor used to resize the
    # image, or marks land at the wrong place (or off-canvas) once scaled.
    view = ViewSink(scale=2, max_fps=1000.0)
    row = _detection_row(tag_id=1, cx=150.0, cy=100.0, half=20.0)
    result = FrameResult(1, 1.0, [row], [])
    with view.subscribe():
        view.handle_frame(_blank_frame(1), result)
        chunk = next(view.jpeg_frames())
    img = _decode_chunk(chunk)
    # Resized to width // 2, height // 2.
    assert img.shape[:2] == (100, 150)
    near_scaled_center = img[45:56, 70:81]
    far_region = img[5:16, 5:16]
    assert not _is_background(near_scaled_center)
    assert _is_background(far_region)


def test_stream_overlay_draws_yolo_boxes_scaled():
    view = ViewSink(scale=2, max_fps=1000.0)
    view.show_yolo = True
    yolo_row = {
        "box_x1": 20.0,
        "box_y1": 20.0,
        "box_x2": 60.0,
        "box_y2": 60.0,
        "center_x": 40.0,
        "center_y": 40.0,
        "confidence": 0.9,
        "decoded": False,
        "tag_id": -1,
    }
    result = FrameResult(1, 1.0, [], [yolo_row])
    with view.subscribe():
        view.handle_frame(_blank_frame(1), result)
        chunk = next(view.jpeg_frames())
    img = _decode_chunk(chunk)
    # Box scaled to (10, 10)-(30, 30); its border should not be background.
    border = img[9:12, 9:31]
    assert not _is_background(border)


def test_missing_yolo_rows_is_harmless():
    view = ViewSink(scale=1, max_fps=1000.0)
    row = _detection_row(tag_id=2, cx=50.0, cy=50.0)
    result = FrameResult(1, 1.0, [row], [])
    with view.subscribe():
        view.handle_frame(_blank_frame(1), result)
        chunk = next(view.jpeg_frames())
    assert b"\xff\xd8" in chunk
    assert view.encode_errors == 0


def test_no_subscribers_retains_no_rows_either():
    view = ViewSink()
    row = _detection_row(tag_id=1, cx=10.0, cy=10.0)
    view.handle_frame(_blank_frame(1), FrameResult(1, 1.0, [row], [row]))
    # Zero-cost property extends to the rows, not just the image.
    assert view.last_frame_number is None
    assert view._latest_detection_rows is None
    assert view._latest_yolo_rows is None


def test_snapshot_png_has_no_overlay():
    # The full-resolution snapshot must stay raw so tag quality is judgeable.
    view = ViewSink(scale=4)
    row = _detection_row(tag_id=1, cx=150.0, cy=100.0, half=20.0)
    result = FrameResult(1, 1.0, [row], [])
    outcome = {}

    def take():
        outcome["png"] = view.snapshot_png(timeout=5.0)

    worker = threading.Thread(target=take)
    worker.start()
    for _ in range(50):
        view.handle_frame(_blank_frame(9, 40, 60), result)
        if "png" in outcome:
            break
    worker.join(timeout=5.0)
    png = outcome["png"]
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert _is_background(img)  # no quad/center drawn onto the raw snapshot


class _ViewStubSource:
    """Two frames then blocking-ish reads, for run_live_session tests."""

    def __init__(self) -> None:
        self.n = 0

    def open(self) -> None:
        pass

    def read(self) -> LiveFrame:
        import time

        time.sleep(0.002)
        self.n += 1
        return _frame(self.n)

    def close(self) -> None:
        pass

    @property
    def describe(self) -> str:
        return "view-stub"


class _RetentionProbe:
    """Records what the view was holding, from inside the session loop.

    Dispatched after the view, so it observes the retention the view just
    decided on for that frame — which is the only place to look: the
    session closes every sink on the way out.
    """

    def __init__(self, view: ViewSink) -> None:
        self._view = view
        self.seen: list[int | None] = []

    def handle(self, result: FrameResult) -> None:
        pass

    def handle_frame(self, frame: LiveFrame, result: FrameResult) -> None:
        self.seen.append(self._view.last_frame_number)

    def close(self) -> None:
        pass


def _run_short_session(view: ViewSink) -> _RetentionProbe:
    from yoto.live.session import run_live_session

    probe = _RetentionProbe(view)
    run_live_session(
        _ViewStubSource(),
        lambda frame: FrameResult(frame.frame_number, frame.timestamp, [], []),
        [view, probe],
        max_frames=2,
    )
    return probe


def test_close_releases_retention_but_keeps_the_view_usable():
    # close() is the per-session sink hook: it must drop what the session
    # retained without retiring the sink.
    view = ViewSink(max_fps=1000.0)
    with view.subscribe():
        view.handle_frame(_frame(5), _result(5))
        assert view.last_frame_number == 5
        view.close()
        assert view.last_frame_number is None
        view.handle_frame(_frame(6), _result(6))
        assert view.last_frame_number == 6


def test_view_still_works_during_a_second_session():
    # The ViewSink is reused for the life of the process, and every
    # session closes every sink. A second session started from the picker
    # must still reach the browser: this is the whole point of the server
    # outliving the session.
    view = ViewSink(max_fps=1000.0)
    with view.subscribe():
        first = _run_short_session(view)
        assert any(n is not None for n in first.seen)
        assert view.last_frame_number is None  # the session's close()

        second = _run_short_session(view)
        assert any(n is not None for n in second.seen), "dead view after one session"

        view.handle_frame(_frame(42), _result(42))
        assert view.last_frame_number == 42
        chunk = next(view.jpeg_frames())
    assert b"\xff\xd8" in chunk  # still encoding, after two sessions
    assert view.encode_errors == 0


def test_shutdown_is_terminal():
    view = ViewSink(max_fps=1000.0)
    view.shutdown()
    with view.subscribe():
        view.handle_frame(_frame(1), _result(1))
        assert view.last_frame_number is None
        assert list(view.jpeg_frames()) == []


def test_retention_lapses_when_a_subscriber_stops_pulling():
    # The leak this guards: starlette cancels the streaming task on a
    # client disconnect without closing the sync generator, so the count
    # can stay raised while nobody is watching. Rewinding the recorded
    # pull time is the same thing as the clock advancing past the grace
    # window, without a real sleep.
    view = ViewSink(max_fps=1000.0)
    with view.subscribe():
        view.handle_frame(_frame(1), _result(1))
        next(view.jpeg_frames())  # one pull, then the client vanishes
        assert view.last_frame_number == 1

        view._last_pull -= view.retain_grace + 1.0
        view.close()  # a session boundary must not matter either way
        view.handle_frame(_frame(2), _result(2))

        assert view.subscribers == 1  # the count is still leaked...
        assert view.last_frame_number is None  # ...but nothing is retained
        assert view._latest is None
        assert view._latest_detection_rows is None


def test_a_pull_revives_retention_after_the_grace_window():
    # Self-healing must go both ways: a stream that resumes pulling (a
    # slow client, a browser tab regaining focus) starts being fed again.
    view = ViewSink(max_fps=1000.0)
    with view.subscribe():
        view._last_pull -= view.retain_grace + 1.0
        view.handle_frame(_frame(1), _result(1))
        assert view.last_frame_number is None

        frames = view.jpeg_frames()
        view.handle_frame(_frame(2), _result(2))  # still stale: no pull yet
        assert view.last_frame_number is None
        threading.Thread(
            target=lambda: [view.handle_frame(_frame(3), _result(3)) for _ in range(50)]
        ).start()
        next(frames)  # pulling stamps the clock, retention resumes
        assert view.last_frame_number == 3


def test_grace_window_adapts_to_max_fps():
    # A slow stream must not be cut off between frames; a fast one still
    # gets a floor so a brief hiccup does not blank it.
    assert ViewSink(max_fps=1.0).retain_grace == 5.0
    assert ViewSink(max_fps=1000.0).retain_grace == 2.0


def test_subscription_release_is_idempotent():
    # Both the stream generator's finally and the response's background
    # task release the same handle; double-releasing must not push the
    # count negative and silently disable retention.
    view = ViewSink()
    subscription = view.open_subscription()
    assert view.subscribers == 1
    subscription.release()
    subscription.release()
    assert view.subscribers == 0
    assert subscription.released


def test_jpeg_frames_stops_when_its_subscription_is_released():
    # An orphaned generator (cancelled response, threadpool thread still
    # alive) must not loop forever holding a threadpool slot.
    view = ViewSink(max_fps=1000.0)
    subscription = view.open_subscription()
    view.handle_frame(_frame(1), _result(1))
    frames = view.jpeg_frames(subscription)
    assert b"\xff\xd8" in next(frames)
    subscription.release()
    with pytest.raises(StopIteration):
        next(frames)


def _overlay_colours(view: ViewSink) -> set[tuple[int, int, int]]:
    """Distinct non-background colours the encoded overlay drew."""
    from yoto.detection import _draw_image_overlay

    image = np.full((40, 60, 3), 10, np.uint8)
    boxes = np.array([[5.0, 5.0, 25.0, 25.0]], dtype=np.float64)
    rows = [_detection_row(7, 30.0, 20.0)]
    out = _draw_image_overlay(
        image,
        boxes,
        rows,
        show_boxes=view.show_yolo,
        show_quads=view.show_quads,
        show_ids=view.show_ids,
    )
    return {tuple(int(c) for c in px) for px in out.reshape(-1, 3) if px.max() > 10}


def test_only_tag_ids_are_drawn_by_default():
    # Blue-ish YOLO box, amber quad, green centre+label: by default only
    # the tag ids, so a crowded view stays readable.
    view = ViewSink()
    colours = _overlay_colours(view)
    assert (255, 100, 0) not in colours, "YOLO box drawn by default"
    assert (0, 200, 255) not in colours, "corner quad drawn by default"
    assert (0, 255, 0) in colours, "tag id marker missing"
    view.show_yolo = view.show_quads = True
    colours = _overlay_colours(view)
    assert (255, 100, 0) in colours and (0, 200, 255) in colours


def test_each_overlay_layer_can_be_turned_off_on_its_own():
    # Display-only toggles: turning a layer off must remove exactly that
    # layer and leave the others drawing.
    view = ViewSink()
    view.show_quads = True

    view.show_yolo = False
    colours = _overlay_colours(view)
    assert (255, 100, 0) not in colours
    assert (0, 200, 255) in colours and (0, 255, 0) in colours

    view.show_yolo, view.show_quads = True, False
    colours = _overlay_colours(view)
    assert (0, 200, 255) not in colours
    assert (255, 100, 0) in colours and (0, 255, 0) in colours

    view.show_quads, view.show_ids = True, False
    colours = _overlay_colours(view)
    assert (0, 255, 0) not in colours
    assert (255, 100, 0) in colours and (0, 200, 255) in colours


def test_turning_every_layer_off_still_encodes_a_frame():
    # The stream must keep working with a bare image; an operator who
    # wants to judge lighting turns all three off.
    view = ViewSink(max_fps=1000.0)
    view.show_yolo = view.show_quads = view.show_ids = False
    subscription = view.open_subscription()
    view.handle_frame(_frame(1), _result(1))
    assert b"\xff\xd8" in next(view.jpeg_frames(subscription))
    subscription.release()


def test_the_encode_path_passes_the_layer_toggles_through(monkeypatch):
    # The toggles are only useful if the encoder actually forwards them;
    # testing the drawing function alone would not catch a missed wiring.
    from yoto import detection

    seen: dict = {}

    def spy(image, boxes_np, rows, **kwargs):
        seen.update(kwargs)
        return image if image.ndim == 3 else image

    monkeypatch.setattr(detection, "_draw_image_overlay", spy)
    view = ViewSink()
    view.show_yolo, view.show_quads, view.show_ids = False, True, False
    view._encode_jpeg(np.full((40, 60, 3), 10, np.uint8), [], [])
    assert seen == {
        "show_boxes": False,
        "show_quads": True,
        "show_ids": False,
        "estimate_rows": [],
        "names": None,
    }

    # And a name mapping reaches the drawing code, or the demo mode would
    # silently keep showing numbers.
    view.names = {99: "Lucie"}
    view._encode_jpeg(np.full((40, 60, 3), 10, np.uint8), [], [])
    assert seen["names"] == {99: "Lucie"}


def test_the_estimate_layer_draws_yolo_and_predicted_but_not_decoded():
    # Each style must actually change pixels, and a decoded entry must
    # not be drawn twice — detection_rows already drew it.
    from yoto.detection import _draw_image_overlay

    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    empty = np.zeros((0, 4), dtype=np.float64)

    def _rows(source):
        return [{"tag_id": 7, "center_x": 40.0, "center_y": 40.0, "source": source}]

    base = _draw_image_overlay(blank, empty, [])
    assert base.sum() == 0, "nothing to draw means nothing drawn"

    filled = _draw_image_overlay(blank, empty, [], estimate_rows=_rows("yolo"))
    predicted = _draw_image_overlay(blank, empty, [], estimate_rows=_rows("predicted"))
    decoded = _draw_image_overlay(blank, empty, [], estimate_rows=_rows("decoded"))

    assert filled.sum() > 0
    assert predicted.sum() > 0
    assert decoded.sum() == 0, "a decoded position is drawn from detection_rows"
    assert not np.array_equal(filled, predicted), "the two styles look alike"


def test_the_estimate_layer_rides_show_ids():
    from yoto.detection import _draw_image_overlay

    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    empty = np.zeros((0, 4), dtype=np.float64)
    rows = [{"tag_id": 7, "center_x": 40.0, "center_y": 40.0, "source": "yolo"}]

    off = _draw_image_overlay(blank, empty, [], estimate_rows=rows, show_ids=False)
    assert off.sum() == 0


def test_the_view_snapshots_the_estimator_alongside_the_pixels():
    from yoto.live.track import TrackEstimator

    view = ViewSink(scale=1, max_fps=5.0)
    est = TrackEstimator()
    view.estimator = est

    result = FrameResult(
        0,
        1000.0,
        [{"frame": 0, "tag_id": 7, "center_x": 40.0, "center_y": 40.0}],
        [],
    )
    est.handle(result)

    frame = LiveFrame(
        image=np.zeros((80, 80, 3), dtype=np.uint8),
        frame_number=0,
        timestamp=1000.0,
    )
    with view.subscribe():
        view.handle_frame(frame, result)
        assert view._latest_estimates == [
            {"tag_id": "7", "center_x": 40.0, "center_y": 40.0, "source": "decoded"}
        ]


def test_closing_the_view_forgets_the_estimates():
    view = ViewSink(scale=1, max_fps=5.0)
    result = FrameResult(0, 1000.0, [], [])
    frame = LiveFrame(
        image=np.zeros((80, 80, 3), dtype=np.uint8),
        frame_number=0,
        timestamp=1000.0,
    )
    with view.subscribe():
        view.handle_frame(frame, result)
    view.close()
    assert view._latest_estimates is None


def test_a_raising_estimator_never_breaks_the_view():
    class _Exploding:
        def positions(self, now=None):
            raise RuntimeError("boom")

    view = ViewSink(scale=1, max_fps=5.0)
    view.estimator = _Exploding()
    result = FrameResult(0, 1000.0, [], [])
    frame = LiveFrame(
        image=np.zeros((80, 80, 3), dtype=np.uint8),
        frame_number=0,
        timestamp=1000.0,
    )
    with view.subscribe():
        view.handle_frame(frame, result)  # must not raise
        assert view._latest_estimates == []


class _StubAlert:
    def __init__(self, zone):
        from yoto.live.zone import Zones

        self.zone = zone
        self.zones = None if zone is None else Zones((zone,))
        self.track_zone = None


@pytest.mark.parametrize(
    "zone_dict",
    [
        {"shape": "rect", "points": [[40, 40], [200, 160]]},
        {"shape": "ellipse", "points": [[40, 40], [200, 160]]},
        {"shape": "polygon", "points": [[40, 40], [200, 40], [120, 160]]},
    ],
)
def test_zone_is_drawn_on_the_stream_scaled(zone_dict):
    from yoto.live.zone import Zone

    view = ViewSink(scale=2, max_fps=1000.0)
    view.alert = _StubAlert(Zone.from_dict(zone_dict))
    view.show_yolo = view.show_quads = view.show_ids = False
    with view.subscribe():
        view.handle_frame(_blank_frame(1), FrameResult(1, 1.0, [], []))
        chunk = next(view.jpeg_frames())
    img = _decode_chunk(chunk)
    # The top edge of each shape passes through full-res (120, 40), i.e.
    # (60, 20) on the half-size stream; far from it stays background.
    assert not _is_background(img[18:23, 57:64])
    assert _is_background(img[2:8, 2:8])


def test_no_zone_draws_nothing_extra():
    view = ViewSink(scale=2, max_fps=1000.0)
    view.alert = _StubAlert(None)
    with view.subscribe():
        view.handle_frame(_blank_frame(1), FrameResult(1, 1.0, [], []))
        chunk = next(view.jpeg_frames())
    assert _is_background(_decode_chunk(chunk)[18:23, 57:64])


def test_classified_estimate_has_its_own_colour():
    from yoto.constants import VIEW_COLOR_CLASSIFIED
    from yoto.detection import _draw_image_overlay

    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    empty = np.zeros((0, 4), dtype=np.float64)
    rows = [{"tag_id": 7, "center_x": 40.0, "center_y": 40.0, "source": "classified"}]
    out = _draw_image_overlay(blank, empty, [], estimate_rows=rows)
    assert tuple(int(v) for v in out[40, 40]) == VIEW_COLOR_CLASSIFIED
