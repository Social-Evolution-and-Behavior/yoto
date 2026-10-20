"""The detection parameters a running live session reads, mutable at runtime.

Three tiers, because the cost of a change is wildly uneven:

* **Tier 1** — every image-enhancement stage plus the YOLO thresholds.
  ``_enhance_and_detect`` and ``model.predict`` read these per frame, so a
  change costs nothing and lands on the next frame.
* **Tier 2** — the AprilTag decoder parameters.  These are bound into the
  C detector at construction and the wrapper exposes no setters, so a
  change means building a new detector: measured at 425 ms on
  ``tag36ARTag``, versus 0.27 ms for a decode.  See
  :mod:`yoto.live.detector`.
* **Tier 3** — the YOLO weights and the tag family.  A weights reload takes
  seconds and a family change also changes the valid ID range, so these are
  reported read-only and need a restart.
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Sequence

from yoto.exceptions import ParamsLockedError, ParamValidationError

if TYPE_CHECKING:  # pragma: no cover
    from yoto.live.track import TrackConfig


#: Panel sections, in the order an operator works through them.
GROUP_YOLO = "Finding tags (YOLO)"
GROUP_ENHANCE = "Image enhancement"
GROUP_DECODE = "Reading tags (AprilTag)"
GROUP_TRACK = "Position estimate"
GROUP_RESTART = "Needs a restart"
GROUP_OTHER = "Other"

GROUP_ORDER: tuple[str, ...] = (
    GROUP_YOLO,
    GROUP_ENHANCE,
    GROUP_DECODE,
    GROUP_TRACK,
    GROUP_RESTART,
    GROUP_OTHER,
)


class ParamDef(NamedTuple):
    """What a parameter is and what values it accepts."""

    tier: int
    kind: type
    lo: float | None = None
    hi: float | None = None
    odd: bool = False
    #: For a string parameter, the values it accepts.  The page renders
    #: these as a menu, and anything else is refused — a misspelt stage
    #: name would otherwise be silently ignored by the enhancement code
    #: and quietly change nothing.
    choices: tuple[str, ...] | None = None
    #: Which section of the panel this knob belongs in.  Grouping by
    #: *purpose* rather than by tier is what makes the panel readable:
    #: tier is a cost model (does this rebuild the decoder?), not a
    #: reason to put the YOLO thresholds next to the sharpening stages.
    group: str = GROUP_OTHER
    #: Shown in the panel instead of the bare key, where the key alone
    #: would mislead.  ``None`` means the key reads fine as-is.
    label: str | None = None


#: Every live-visible parameter, its tier, and its accepted range.
PARAM_SPEC: dict[str, ParamDef] = {
    # -- tier 1: YOLO and reprojection, read per frame -------------------
    "conf": ParamDef(1, float, 0.0, 1.0, group=GROUP_YOLO),
    "iou": ParamDef(1, float, 0.0, 1.0, group=GROUP_YOLO),
    "pad_ratio": ParamDef(1, float, 0.0, 2.0, group=GROUP_YOLO),
    "max_offset_ratio": ParamDef(1, float, 0.0, 10.0, group=GROUP_YOLO),
    "max_tag_id": ParamDef(1, int, 0, 100000, group=GROUP_YOLO),
    # A list of tag IDs to discard, editable live: the knob a behavioural
    # experimenter reaches for when a tag falls off an ant and starts
    # producing junk detections mid-run.
    "silence_ids": ParamDef(1, list, group=GROUP_YOLO),
    # Skip YOLO and decode the whole frame instead.  Live because it is
    # the first thing to try when nothing is decoding: it answers "is
    # YOLO missing the tags, or is the decoder failing on them?" without
    # ending the session.
    "no_yolo": ParamDef(
        1, bool, group=GROUP_YOLO, label="skip YOLO, decode the whole frame"
    ),
    # -- tier 1: the track estimator, read per frame ---------------------
    # Live-editable like any other tier-1 knob, so they lock with a saving
    # session and land in the change log.  Stored in their own bucket:
    # ``apriltag_params`` goes straight to the C detector, which has no
    # such parameter.
    # One switch for the whole estimate, because turning it off otherwise
    # meant `track_fill` false *and* `track_horizon_s` zero, in two
    # different widgets.
    "no_interpolation": ParamDef(
        1,
        bool,
        group=GROUP_TRACK,
        label="no interpolation — decoded positions only",
    ),
    "track_horizon_s": ParamDef(1, float, 0.0, 5.0, group=GROUP_TRACK),
    "track_window": ParamDef(1, int, 2, 10, group=GROUP_TRACK),
    "track_max_speed": ParamDef(1, float, 0.0, None, group=GROUP_TRACK),
    "track_fill": ParamDef(
        1, bool, group=GROUP_TRACK, label="fill gaps from YOLO boxes"
    ),
    "track_fill_multiplier": ParamDef(1, float, 0.0, 10.0, group=GROUP_TRACK),
    "track_fill_max_chain": ParamDef(1, int, 0, 100, group=GROUP_TRACK),
    "track_fill_max_drift": ParamDef(1, float, 0.0, 50.0, group=GROUP_TRACK),
    # -- tier 1: enhancement stages, read per frame ----------------------
    "no_enhance": ParamDef(1, bool, group=GROUP_ENHANCE),
    # The three stage choices.  Live because the `ir` preset sets all
    # three, and a preset that could only be applied in part would leave
    # the operator believing they were in IR mode while three stages of
    # the enhancement chain disagreed.
    "contrast_method": ParamDef(
        1,
        str,
        choices=("simple", "cv2", "clahe", "adaptive", "none"),
        group=GROUP_ENHANCE,
    ),
    "tone_map": ParamDef(1, str, choices=("none", "sqrt", "log"), group=GROUP_ENHANCE),
    "upscale_interp": ParamDef(
        1,
        str,
        choices=("lanczos", "cubic", "linear", "nearest"),
        group=GROUP_ENHANCE,
    ),
    "invert": ParamDef(1, bool, group=GROUP_ENHANCE),
    "upscale": ParamDef(1, float, 1.0, 8.0, group=GROUP_ENHANCE),
    "use_unsharp": ParamDef(1, bool, group=GROUP_ENHANCE),
    "kernel_size": ParamDef(1, int, 1, 31, odd=True, group=GROUP_ENHANCE),
    "sigma": ParamDef(1, float, 0.0, 20.0, group=GROUP_ENHANCE),
    "amount": ParamDef(1, float, 0.0, 10.0, group=GROUP_ENHANCE),
    "contrast_factor": ParamDef(1, float, 0.0, 10.0, group=GROUP_ENHANCE),
    "use_gamma": ParamDef(1, bool, group=GROUP_ENHANCE),
    "gamma": ParamDef(1, float, 0.1, 5.0, group=GROUP_ENHANCE),
    "use_median_blur": ParamDef(1, bool, group=GROUP_ENHANCE),
    "median_ksize": ParamDef(1, int, 1, 31, odd=True, group=GROUP_ENHANCE),
    "use_bilateral": ParamDef(1, bool, group=GROUP_ENHANCE),
    "bilateral_d": ParamDef(1, int, 1, 25, group=GROUP_ENHANCE),
    "bilateral_sigma_color": ParamDef(1, float, 0.0, 300.0, group=GROUP_ENHANCE),
    "bilateral_sigma_space": ParamDef(1, float, 0.0, 300.0, group=GROUP_ENHANCE),
    "use_wiener": ParamDef(1, bool, group=GROUP_ENHANCE),
    "wiener_psf_radius": ParamDef(1, float, 0.0, 20.0, group=GROUP_ENHANCE),
    "wiener_noise_level": ParamDef(1, float, 0.0, 1.0, group=GROUP_ENHANCE),
    "clahe_clip": ParamDef(1, float, 0.0, 40.0, group=GROUP_ENHANCE),
    "clahe_grid": ParamDef(1, int, 1, 64, group=GROUP_ENHANCE),
    "adapt_block": ParamDef(1, int, 3, 255, odd=True, group=GROUP_ENHANCE),
    "adapt_gaussian": ParamDef(1, bool, group=GROUP_ENHANCE),
    "cv2_alpha": ParamDef(1, float, 0.0, 10.0, group=GROUP_ENHANCE),
    "cv2_beta": ParamDef(1, float, -255.0, 255.0, group=GROUP_ENHANCE),
    # -- tier 2: bound into the AprilTag detector ------------------------
    "decimate": ParamDef(2, float, 1.0, 8.0, group=GROUP_DECODE),
    "blur": ParamDef(2, float, 0.0, 5.0, group=GROUP_DECODE),
    "refine_edges": ParamDef(2, int, 0, 1, group=GROUP_DECODE),
    "decode_sharpening": ParamDef(2, float, 0.0, 20.0, group=GROUP_DECODE),
    "max_hamming": ParamDef(2, int, 0, 5, group=GROUP_DECODE),
    # -- tier 3: restart required ----------------------------------------
    "tag_family": ParamDef(3, str, group=GROUP_RESTART),
    "yolo_weights": ParamDef(3, str, group=GROUP_RESTART),
}

#: The keys whose change forces a detector rebuild.  The other two tiers
#: need no such set: tier 1 is read per frame and tier 3 is rejected by
#: :meth:`LiveParams._validate`, both from ``PARAM_SPEC`` directly.
TIER2: frozenset[str] = frozenset(k for k, v in PARAM_SPEC.items() if v.tier == 2)

#: Tier-1 keys that live on the snapshot itself rather than in the
#: ``apriltag_params`` dict.
_SCALARS: frozenset[str] = frozenset(
    {
        "conf",
        "iou",
        "pad_ratio",
        "max_offset_ratio",
        "max_tag_id",
        "silence_ids",
        "no_yolo",
    }
)

#: Tier-1 keys the track estimator reads, kept in their own dict.  They
#: are neither snapshot scalars nor AprilTag decoder parameters, and a
#: lighting preset never touches them.
TRACK_KEYS: frozenset[str] = frozenset(
    {
        "track_horizon_s",
        "track_window",
        "track_max_speed",
        "track_fill",
        "track_fill_multiplier",
        "track_fill_max_chain",
        "track_fill_max_drift",
        "no_interpolation",
    }
)


#: Values the enhancement chain uses for keys nothing has set.  Needed
#: because a "back to default" that only reset the keys the simple
#: pipeline happens to mention would leave a preset's other keys in
#: place — after the ``ir`` preset, ``tone_map`` would still be ``sqrt``
#: and ``upscale`` still 1.5, which is a half-reset presented as a
#: whole one.  Checked against the consuming code by
#: ``test_live_params.py``, so a changed fallback cannot drift silently.
_ABSENT_VALUE: dict[str, Any] = {
    "no_enhance": False,
    "invert": False,
    "use_unsharp": False,
    "use_gamma": False,
    "use_median_blur": False,
    "use_bilateral": False,
    "use_wiener": False,
    "adapt_gaussian": True,
    "contrast_method": "simple",
    "tone_map": "none",
    "upscale_interp": "lanczos",
    "upscale": 1.0,
    "gamma": 1.0,
    "median_ksize": 3,
    "bilateral_d": 5,
    "bilateral_sigma_color": 50.0,
    "bilateral_sigma_space": 50.0,
    "wiener_psf_radius": 2.0,
    "wiener_noise_level": 0.01,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "adapt_block": 21,
    "cv2_alpha": 1.0,
    "cv2_beta": 0.0,
}


def builtin_defaults() -> dict[str, Any]:
    """The enhancement and decode chain with no preset applied.

    The inverse of applying a preset, and scoped the same way: every key
    a preset can set, and nothing else.  The YOLO thresholds and the tag
    ceiling are deliberately untouched — those are the operator's
    experiment settings, not part of a lighting mode, and no preset
    changes them either.
    """
    from yoto.detection import _build_apriltag_params_simple

    shipped = _build_apriltag_params_simple()
    out: dict[str, Any] = {}
    for name, spec in PARAM_SPEC.items():
        if spec.tier == 3 or name in _SCALARS or name in TRACK_KEYS:
            continue
        if name in shipped:
            value = shipped[name]
        elif name in _ABSENT_VALUE:
            value = _ABSENT_VALUE[name]
        else:  # pragma: no cover - the test below makes this unreachable
            continue
        if spec.kind is int and isinstance(value, (tuple, list)):
            value = value[0]
        out[name] = value
    return out


def _json_safe(value: Any) -> Any:
    """Map a non-finite float to ``None``; copy a list; pass the rest through.

    The copy matters: ``describe()`` would otherwise hand the browser
    layer the very list a running session reads, and a caller mutating
    what it was given would change detection behaviour.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return list(value)
    return value


class ParamSnapshot(NamedTuple):
    """An immutable read of the parameters, taken once per frame."""

    apriltag_params: dict[str, Any]
    conf: float
    iou: float
    pad_ratio: float
    max_offset_ratio: float
    max_tag_id: int
    #: The silenced IDs as the detection code wants them — an ``int64``
    #: array, or ``None`` when nothing is silenced.  Built once per edit
    #: rather than once per frame.
    silence_ids: Any | None
    #: Decode the whole frame instead of YOLO crops.
    no_yolo: bool


class LiveParams:
    """Process-lifetime detection parameters, safely mutable at runtime.

    **Lifetime is the process, not the session.** Edits made with no
    session running must apply to the next one, so this object outlives
    any session and has no per-session teardown.  (C1's worst defect was
    the mirror image of this: a process-lifetime ``ViewSink`` whose
    per-session ``close()`` set an irreversible flag.)
    """

    def __init__(
        self,
        apriltag_params: dict[str, Any],
        *,
        conf: float,
        iou: float,
        pad_ratio: float,
        max_offset_ratio: float,
        max_tag_id: int,
        silence_ids: Sequence[int] | None,
        tag_family: str,
        yolo_weights: str,
        no_yolo: bool = False,
        track: "TrackConfig | None" = None,
    ) -> None:
        self._lock = threading.Lock()
        self._apriltag = dict(apriltag_params)
        self._scalars: dict[str, Any] = {
            "conf": conf,
            "iou": iou,
            "pad_ratio": pad_ratio,
            "max_offset_ratio": max_offset_ratio,
            "max_tag_id": max_tag_id,
            "silence_ids": (
                [] if silence_ids is None else sorted({int(v) for v in silence_ids})
            ),
            "no_yolo": bool(no_yolo),
        }
        self._silence_array: Any | None = None
        self._rebuild_silence_array()

        from yoto.live.track import TRACK_DEFAULTS

        cfg = track or TRACK_DEFAULTS
        self._track: dict[str, Any] = {
            "track_horizon_s": cfg.horizon_s,
            "track_window": cfg.window,
            "track_max_speed": cfg.max_speed,
            "track_fill": cfg.fill,
            "track_fill_multiplier": cfg.fill_multiplier,
            "track_fill_max_chain": cfg.fill_max_chain,
            "track_fill_max_drift": cfg.fill_max_drift,
            "no_interpolation": cfg.no_interpolation,
        }
        self._tier3 = {"tag_family": tag_family, "yolo_weights": yolo_weights}
        self._changes: list[dict[str, Any]] = []
        self.locked = False
        self.changed_midrun = False
        #: Called just before YOLO is switched back on, so the weights
        #: are loaded on the caller's thread rather than the detection
        #: thread.  Set by the live CLI; ``None`` everywhere else.
        self.on_enable_yolo: Callable[[], Any] | None = None

    def _rebuild_silence_array(self) -> None:
        """Refresh the ``int64`` array ``snapshot()`` hands the detector.

        Kept next to the list it mirrors so an edit pays the conversion
        once, not once per frame.  Caller holds ``_lock`` (or is still in
        ``__init__``).
        """
        import numpy as np

        ids = self._scalars["silence_ids"]
        self._silence_array = np.asarray(ids, dtype=np.int64) if ids else None

    # -- reading -----------------------------------------------------------

    def snapshot(self) -> ParamSnapshot:
        """An immutable read for one frame's work."""
        with self._lock:
            return ParamSnapshot(
                apriltag_params=dict(self._apriltag),
                conf=self._scalars["conf"],
                iou=self._scalars["iou"],
                pad_ratio=self._scalars["pad_ratio"],
                max_offset_ratio=self._scalars["max_offset_ratio"],
                max_tag_id=self._scalars["max_tag_id"],
                silence_ids=self._silence_array,
                no_yolo=self._scalars["no_yolo"],
            )

    def track_config(self) -> "TrackConfig":
        """An immutable read of the estimator's knobs, for one frame."""
        from yoto.live.track import TrackConfig

        with self._lock:
            return TrackConfig(
                horizon_s=self._track["track_horizon_s"],
                window=self._track["track_window"],
                max_speed=self._track["track_max_speed"],
                fill=self._track["track_fill"],
                fill_multiplier=self._track["track_fill_multiplier"],
                fill_max_chain=self._track["track_fill_max_chain"],
                fill_max_drift=self._track["track_fill_max_drift"],
                no_interpolation=self._track["no_interpolation"],
            )

    def describe(self) -> dict[str, Any]:
        """Everything the browser needs to render the controls.

        The UI is generated from this, so adding a knob to
        :data:`PARAM_SPEC` needs no matching UI code.

        Values are made JSON-safe: a non-finite float (``max_offset_ratio``
        is stored as ``inf`` when ``--tag-offset-filter False`` disables
        the check) is reported as ``None`` rather than ``inf`` — plain
        ``json.dumps`` emits the bare, non-standard token ``Infinity`` for
        the latter, which is not valid JSON and fails ``JSON.parse`` on
        the browser side.  ``None`` here means "not applicable / the
        filter is disabled", not "unset"; the stored value is untouched,
        so the detection pipeline still sees the real ``inf``.
        """
        with self._lock:
            out: dict[str, Any] = {}
            for name, spec in PARAM_SPEC.items():
                if name in _SCALARS:
                    value: Any = self._scalars[name]
                elif name in TRACK_KEYS:
                    value = self._track[name]
                elif spec.tier == 3:
                    value = self._tier3[name]
                else:
                    value = self._apriltag.get(name)
                out[name] = {
                    "value": _json_safe(value),
                    "tier": spec.tier,
                    "range": [spec.lo, spec.hi],
                    "kind": spec.kind.__name__,
                    "choices": list(spec.choices) if spec.choices else None,
                    # The odd-only constraint is reported so the panel can
                    # pick a ``step`` that cannot land on a value the
                    # validator always rejects (a 1-step arrow click on
                    # ``kernel_size`` was a guaranteed 422).
                    "odd": spec.odd,
                    "editable": spec.tier != 3 and not self.locked,
                    "group": spec.group,
                    "label": spec.label or name,
                }
            return {
                "locked": self.locked,
                "changed_midrun": self.changed_midrun,
                # Section order lives here rather than in the page, so a
                # new group needs no matching JavaScript.
                "groups": list(GROUP_ORDER),
                "params": out,
            }

    def change_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._changes)

    # -- writing -----------------------------------------------------------

    def _validate(self, changes: dict[str, Any]) -> None:
        for name, value in changes.items():
            spec = PARAM_SPEC.get(name)
            if spec is None:
                raise ParamValidationError(f"Unknown parameter {name!r}")
            if spec.tier == 3:
                raise ParamValidationError(
                    f"{name!r} cannot be changed while running — "
                    "restart the session to change it"
                )
            if spec.kind is bool:
                if not isinstance(value, bool):
                    raise ParamValidationError(f"{name!r} must be true or false")
                continue
            if spec.choices is not None:
                if value not in spec.choices:
                    raise ParamValidationError(
                        f"{name!r} must be one of "
                        f"{', '.join(spec.choices)}; got {value!r}"
                    )
                continue
            if spec.kind is list:
                if not isinstance(value, (list, tuple)):
                    raise ParamValidationError(
                        f"{name!r} must be a list of whole tag IDs"
                    )
                for item in value:
                    # ``bool`` is an ``int`` subclass, and a JSON number
                    # with a decimal point arrives as a float: neither is
                    # a tag ID.
                    if isinstance(item, bool) or not isinstance(item, int):
                        raise ParamValidationError(
                            f"{name!r} must be a list of whole tag IDs, "
                            f"got {item!r}"
                        )
                    if item < 0:
                        raise ParamValidationError(
                            f"{name!r} tag IDs cannot be negative, got {item!r}"
                        )
                continue
            if isinstance(value, bool):
                # ``bool`` is a subclass of ``int``, so ``float(True)`` is
                # a silently in-range 1.0: a client sending ``true`` for
                # ``conf`` would max the threshold and stop all detection
                # while the route reported success.
                raise ParamValidationError(f"{name!r} must be a number, got {value!r}")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ParamValidationError(
                    f"{name!r} must be a number, got {value!r}"
                ) from exc
            if spec.lo is not None and numeric < spec.lo:
                raise ParamValidationError(
                    f"{name!r} must be >= {spec.lo}, got {value!r}"
                )
            if spec.hi is not None and numeric > spec.hi:
                raise ParamValidationError(
                    f"{name!r} must be <= {spec.hi}, got {value!r}"
                )
            if spec.odd and spec.kind is int:
                int_val = int(numeric)
                if int_val % 2 == 0:
                    raise ParamValidationError(
                        f"{name!r} must be an odd integer, got {int_val}"
                    )

    def update(self, changes: dict[str, Any], *, frame: int | None = None) -> bool:
        """Apply *changes*; return True when a tier-2 key moved.

        The caller then asks :class:`~yoto.live.detector.DetectorHolder` to
        rebuild.  This object deliberately holds no reference to the
        holder: the holder already reads these params, and a back-reference
        would make the two mutually dependent and awkward to test alone.

        Validation happens before anything is applied, so a rejected batch
        leaves the session running exactly what it ran before.
        """
        # Deliberately outside the lock below: loading YOLO weights takes
        # seconds, and ``snapshot()`` reads through that same lock once
        # per frame on the detection thread.  Holding it across a model
        # load would stall detection for the whole load.
        hook = self.on_enable_yolo
        if (
            hook is not None
            and changes.get("no_yolo") is False
            and not self.locked
            and self._scalars["no_yolo"]
        ):
            hook()

        with self._lock:
            if self.locked:
                raise ParamsLockedError(
                    "Parameters are locked while a saving session runs. "
                    "Unlock to change them; the run will no longer be uniform."
                )
            self._validate(changes)
            needs_rebuild = False
            for name, value in changes.items():
                spec = PARAM_SPEC[name]
                if spec.kind is bool:
                    coerced = value
                elif spec.kind is list:
                    # Sorted and de-duplicated so the change log records a
                    # real change rather than a reordering.
                    coerced = sorted({int(v) for v in value})
                else:
                    coerced = spec.kind(value)
                if name in _SCALARS:
                    old = self._scalars[name]
                    self._scalars[name] = coerced
                elif name in TRACK_KEYS:
                    old = self._track[name]
                    self._track[name] = coerced
                else:
                    old = self._apriltag.get(name)
                    self._apriltag[name] = coerced
                if name == "silence_ids":
                    self._rebuild_silence_array()
                if old != coerced:
                    self._changes.append(
                        {"frame": frame, "knob": name, "old": old, "new": coerced}
                    )
                    if frame is not None:
                        self.changed_midrun = True
                    if name in TIER2:
                        needs_rebuild = True
            return needs_rebuild

    # -- the lock ----------------------------------------------------------

    def lock(self) -> None:
        with self._lock:
            self.locked = True

    def release(self) -> None:
        """Release a session-held lock.  Not the user-facing override.

        Called by ``run_session`` when a saving session it locked ends, so
        the lock does not outlive that one session.  ``unlock(acknowledged)``
        is the deliberate human override and is unaffected by this — it
        keeps requiring the acknowledgement regardless of what a session
        does.
        """
        with self._lock:
            self.locked = False

    def unlock(self, acknowledged: bool) -> None:
        """Unlock the controls.  *acknowledged* must be explicitly true.

        The caller is expected to have shown the user what unlocking costs;
        requiring the flag keeps an accidental unlock from a stray request.
        """
        if not acknowledged:
            raise ParamsLockedError(
                "Unlocking requires acknowledging that the run will no "
                "longer be uniform"
            )
        with self._lock:
            self.locked = False

    # -- per-session provenance ---------------------------------------------

    def begin_session(self) -> None:
        """Clear per-session provenance at the start of a session.

        A change made with no session running is the *next* session's
        starting configuration, not a mid-run edit of it — so this must be
        called at session start, not session end, or a clean session would
        inherit the previous one's ``changed_midrun`` flag and change log.
        """
        with self._lock:
            self.changed_midrun = False
            self._changes.clear()
