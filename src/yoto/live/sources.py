"""Frame sources for ``yoto live``.

A source yields full frames plus the camera's own frame number, which is
what lets a live pickle share frame numbering with the recorded video.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, NamedTuple, Protocol

import cv2

from yoto._types import Image
from yoto.exceptions import LiveSessionError

logger = logging.getLogger(__name__)

MOTIF_SCHEME = "motif://"

#: A recording chunk: ``000000.mp4`` beside ``000000.npz``.
_CHUNK_RE = re.compile(r"^(\d+)\.(mp4|avi|mkv|mov)$", re.IGNORECASE)

#: Frame rate assumed when a directory carries neither sidecar
#: timestamps nor a usable rate in the video header.
_FALLBACK_FPS: float = 10.0


class LiveFrame(NamedTuple):
    """One frame off a live source."""

    image: Image
    frame_number: int
    timestamp: float


class FrameSource(Protocol):
    """A live source of frames."""

    def open(self) -> None:
        """Connect. Raises :class:`LiveSessionError` on failure."""

    def read(self) -> LiveFrame:
        """Block until the next frame. Raises on a read failure."""

    def close(self) -> None:
        """Release the connection. Must be safe to call twice."""

    @property
    def describe(self) -> str:
        """Human-readable identity, safe to log and to stamp in attrs."""


class OpenCVSource:
    """A ``cv2.VideoCapture`` source: webcam index, RTSP URL, GStreamer.

    Frame numbers come from a local counter starting at 0 — unlike Motif,
    OpenCV exposes no authoritative camera frame number for a live
    stream.
    """

    def __init__(self, spec: int | str) -> None:
        self.spec = spec
        self._cap: Any = None
        self._counter = 0

    def open(self) -> None:
        cap = cv2.VideoCapture(self.spec)
        if not cap.isOpened():
            raise LiveSessionError(f"Cannot open live source: {self.spec!r}")
        self._cap = cap

    def read(self) -> LiveFrame:
        if self._cap is None:
            raise LiveSessionError("read() before open()")
        ok, frame = self._cap.read()
        if not ok:
            raise LiveSessionError(f"Frame read failed on {self.spec!r}")
        frame_number = self._counter
        self._counter += 1
        return LiveFrame(frame, frame_number, time.time())

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def describe(self) -> str:
        return f"opencv:{self.spec}"


class DirectorySource:
    """Replay a recording directory as though it were a live camera.

    Motif writes a recording as numbered chunks — ``000000.mp4`` beside
    ``000000.npz`` — and the sidecar carries the camera's own frame
    numbers and capture timestamps.  Replaying those rather than
    inventing new ones is the point: the session sees the frame
    numbering and the inter-frame gaps the original run produced, so
    everything that reasons about elapsed time — the track estimator's
    horizon, the ``_frames`` table, the lag readout — behaves as it did
    on the day, and the frame numbers are the camera's real ones
    (millions in, for a long run) rather than a counter starting at zero.

    Paced to real time by default, because a view that never drops a
    frame is not the thing under test.  ``speed`` scales that; ``0``
    replays as fast as the decoder manages.
    """

    def __init__(
        self,
        directory: str,
        *,
        speed: float = 1.0,
        loop: bool = False,
    ) -> None:
        self.directory = directory
        self.speed = speed
        self.loop = loop
        self._chunks: list[str] = []
        self._chunk = 0
        self._cap: Any = None
        self._numbers: Any = None
        self._times: Any = None
        self._index = 0
        self._counter = 0
        self._finished = False
        #: Wall clock and capture clock at the first frame, so pacing is
        #: measured against the recording's own timeline rather than
        #: accumulating one sleep's error per frame.
        self._wall0: float | None = None
        self._stamp0: float | None = None

    # -- discovery ---------------------------------------------------------

    def _discover(self) -> list[str]:
        try:
            names = os.listdir(self.directory)
        except OSError as exc:
            raise LiveSessionError(f"Cannot read {self.directory!r}: {exc}") from exc
        chunks = sorted(
            (n for n in names if _CHUNK_RE.match(n)),
            key=lambda n: int(_CHUNK_RE.match(n).group(1)),  # type: ignore[union-attr]
        )
        if not chunks:
            raise LiveSessionError(
                f"No numbered video chunks in {self.directory!r}.  A "
                "recording directory holds 000000.mp4, 000001.mp4, ..."
            )
        return [os.path.join(self.directory, n) for n in chunks]

    def _load_chunk(self, index: int) -> None:
        """Open chunk *index* and its sidecar.  Raises if it will not open."""
        self._release_cap()
        path = self._chunks[index]
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise LiveSessionError(f"Cannot open recording chunk {path!r}")
        self._cap = cap
        self._index = 0
        self._numbers = None
        self._times = None

        sidecar = os.path.splitext(path)[0] + ".npz"
        if os.path.isfile(sidecar):
            try:
                import numpy as np

                with np.load(sidecar) as data:
                    self._numbers = data["frame_number"]
                    self._times = data["frame_time"]
            except Exception:
                # A damaged sidecar costs authenticity, not the replay:
                # fall back to counting frames and the header's rate.
                logger.warning(
                    "Ignoring unreadable sidecar %s; frame numbers and "
                    "timestamps will be synthesised",
                    sidecar,
                    exc_info=True,
                )
                self._numbers = None
                self._times = None

        if self._times is None:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._fps = fps if fps > 0 else _FALLBACK_FPS
        else:
            self._fps = _FALLBACK_FPS

    def _release_cap(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # -- protocol ----------------------------------------------------------

    def open(self) -> None:
        self._chunks = self._discover()
        self._chunk = 0
        self._counter = 0
        self._finished = False
        self._wall0 = None
        self._stamp0 = None
        self._load_chunk(0)
        logger.info("Replaying %d chunk(s) from %s", len(self._chunks), self.directory)

    def _stamp(self) -> tuple[int, float]:
        """Frame number and capture time for the frame just read."""
        if self._numbers is not None and self._index < len(self._numbers):
            return int(self._numbers[self._index]), float(self._times[self._index])
        # No sidecar: keep a continuous counter across chunks and derive
        # a capture clock from the frame rate, so gaps still mean seconds.
        return self._counter, (self._stamp0 or time.time()) + self._counter / self._fps

    def _pace(self, stamp: float) -> None:
        """Sleep until this frame is due, against the recording's clock."""
        if self.speed <= 0:
            return
        now = time.monotonic()
        if self._wall0 is None or self._stamp0 is None:
            self._wall0, self._stamp0 = now, stamp
            return
        due = self._wall0 + (stamp - self._stamp0) / self.speed
        if due > now:
            time.sleep(due - now)

    def read(self) -> LiveFrame:
        if self._cap is None:
            raise LiveSessionError("read() before open()")

        while True:
            ok, frame = self._cap.read()
            if ok:
                break
            # This chunk is done; move to the next one.
            if self._chunk + 1 < len(self._chunks):
                self._chunk += 1
                self._load_chunk(self._chunk)
                continue
            if self.loop:
                self._chunk = 0
                self._load_chunk(0)
                # Restart the pacing baseline, or the replay would try to
                # catch up on the whole recording's worth of elapsed time.
                self._wall0 = None
                self._stamp0 = None
                continue
            self._finished = True
            raise LiveSessionError(f"End of recording {self.directory!r}")

        number, stamp = self._stamp()
        if self._stamp0 is None:
            self._stamp0 = stamp
        self._pace(stamp)
        self._index += 1
        self._counter += 1
        return LiveFrame(frame, number, stamp)

    def close(self) -> None:
        self._release_cap()

    @property
    def finished(self) -> bool:
        """True once the last chunk has been read and looping is off.

        The session watchdog polls this: a source that has run out
        delivers no more frames, so nothing else would notice.
        """
        return self._finished

    @property
    def describe(self) -> str:
        return f"dir:{self.directory}"


class MotifSource:
    """The Motif image stream, via the ``motifapi`` package.

    ``motifapi`` is imported inside :meth:`open` so that importing
    ``yoto.live`` works on machines without it.
    """

    def __init__(
        self,
        host: str,
        serial: str,
        api_key: str,
        bayer: str = "BayerBG2BGR",
    ) -> None:
        self.host = host
        self.serial = serial
        self.bayer = bayer
        self._api_key = api_key
        self._stream: Any = None
        self._bayer_code: int | None = None

    def _resolve_bayer_code(self) -> int | None:
        """Map the ``--bayer`` value to an OpenCV conversion constant.

        ``none`` means the stream is already BGR or gray and needs no
        conversion.
        """
        if self.bayer.lower() == "none":
            return None
        name = "COLOR_" + self.bayer
        code = getattr(cv2, name, None)
        if code is None:
            raise LiveSessionError(
                f"--bayer {self.bayer!r} is not an OpenCV conversion "
                f"(no cv2.{name}).  Examples: BayerBG2BGR, BayerRG2BGR, none."
            )
        return int(code)

    def open(self) -> None:
        try:
            from motifapi import MotifApi
        except ImportError as exc:  # pragma: no cover - env dependent
            raise LiveSessionError(
                "motifapi is required for motif:// sources and is not "
                "installed.  It is not on PyPI — install it from the "
                "loopbio-provided package."
            ) from exc

        self._bayer_code = self._resolve_bayer_code()
        api = MotifApi(self.host, self._api_key)
        api.call("version")
        stream = api.get_stream(
            serial=self.serial, stream_type=MotifApi.STREAM_TYPE_IMAGE
        )
        if stream is None:
            raise LiveSessionError(
                f"No image stream for camera {self.serial} on {self.host}"
            )
        self._stream = stream

    def read(self) -> LiveFrame:
        if self._stream is None:
            raise LiveSessionError("read() before open()")
        image, md = self._stream.get_next_image(copy=False)
        if self._bayer_code is not None:
            image = cv2.cvtColor(image, self._bayer_code)
        return LiveFrame(image, int(md["frame_number"]), float(md["timestamp"]))

    def close(self) -> None:
        self._stream = None

    @property
    def describe(self) -> str:
        return f"motif://{self.host}/{self.serial}"


def parse_source(
    spec: str,
    *,
    api_key: str | None = None,
    bayer: str = "BayerBG2BGR",
    replay_speed: float = 1.0,
    replay_loop: bool = False,
) -> FrameSource:
    """Build a :class:`FrameSource` from a CLI source spec.

    ``motif://<host>/<serial>`` gives a :class:`MotifSource`; a directory
    gives a :class:`DirectorySource` that replays a recording as though
    it were the camera; a bare integer gives a webcam index; anything
    else is handed to OpenCV as a URL or pipeline string.
    """
    if spec.startswith(MOTIF_SCHEME):
        rest = spec[len(MOTIF_SCHEME) :]
        parts = [p for p in rest.split("/") if p]
        if len(parts) != 2:
            raise LiveSessionError(
                f"Malformed source {spec!r}; expected " "motif://<host>/<camera-serial>"
            )
        if not api_key:
            raise LiveSessionError(f"No Motif API key available for host {parts[0]!r}")
        return MotifSource(parts[0], parts[1], api_key, bayer=bayer)

    if os.path.isdir(spec):
        return DirectorySource(spec, speed=replay_speed, loop=replay_loop)

    try:
        return OpenCVSource(int(spec))
    except ValueError:
        return OpenCVSource(spec)
