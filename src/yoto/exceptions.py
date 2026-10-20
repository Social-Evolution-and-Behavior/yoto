"""Custom exception hierarchy for the YOTO package."""

from __future__ import annotations


class YotoError(Exception):
    """Base exception for all YOTO errors."""


class VideoReadError(YotoError):
    """Raised when a video file cannot be opened or read."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"Cannot open video file: {path}")


class ModelLoadError(YotoError):
    """Raised when a model -- YOLO weights or the tag classifier -- fails to load."""

    def __init__(
        self, weights_path: str, reason: str = "", kind: str = "YOLO weights"
    ) -> None:
        self.weights_path = weights_path
        msg = f"Failed to load {kind}: {weights_path}"
        if reason:
            msg += f" ({reason})"
        super().__init__(msg)


class EmptyTrackingError(YotoError):
    """Raised when a tracking DataFrame has no usable tags to clean.

    Triggered by :func:`yoto.cleaning.clean_tracking_data` when the input
    is empty, has no tag columns, or has no tag whose detection count
    reaches the ``min_detections`` threshold.  Lets the CLI distinguish
    "nothing to do" from a real failure and skip without writing output.
    """


class EncoderError(YotoError):
    """Raised when no working ffmpeg encoder can be found or when ffmpeg
    dies mid-encode."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or (
                "No working ffmpeg encoder found. "
                "Install ffmpeg with nvenc or libx264 support."
            )
        )


class LiveSessionError(YotoError):
    """Raised for fatal conditions in a ``yoto live`` session.

    Covers a source that cannot be opened, an unresolvable Motif API
    key, a recording that cannot be started, and a session that would
    have nowhere to write its output.  Transient per-frame failures are
    counted and logged instead of raised — a live session must survive
    them.
    """


class ParamValidationError(LiveSessionError):
    """Raised when a live parameter change is malformed or out of range.

    Distinct from a bare :class:`LiveSessionError` because the live routes
    already map that to HTTP 400 ("could not start a session"); a rejected
    knob is a 422 and must not be conflated with it.
    """


class ParamsLockedError(LiveSessionError):
    """Raised when a parameter change is attempted while the knobs are locked.

    Parameters lock while a *saving* session runs, because changing one
    mid-run makes the tracking data non-uniform while the pickle records a
    single value per knob.  Mapped to HTTP 409.
    """
