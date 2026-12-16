"""Zone shapes, the watch list and the dwell state machine of the zone alert.

Pure code: no threads, no I/O.  ``DwellAlert.step`` is called once per frame
with the estimator's positions and says when a tag has been in the zone long
enough.  Only time the tag was read (decoded, or a confident unambiguous YOLO
fill) counts; a prediction pauses the clock, leaving the zone resets it.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from yoto.constants import (
    LIVE_ALERT_CHANNEL,
    LIVE_ALERT_ELLIPSE_MIN_POINTS,
    LIVE_ALERT_MAX_ID_RANGE,
    LIVE_ALERT_DWELL_S,
    LIVE_ALERT_FILL_MIN_CONF,
    LIVE_ALERT_MAX_STEP_S,
    LIVE_ALERT_REARM,
    LIVE_ALERT_REARM_BOX_CONF,
    LIVE_ALERT_REARM_CHOICES,
    LIVE_ALERT_REARM_EMPTY_S,
)

SHAPES = ("rect", "ellipse", "polygon")
_EPS = 1e-9


class Zone(NamedTuple):
    """A region of the full-resolution frame."""

    shape: str
    points: tuple[tuple[float, float], ...]

    @classmethod
    def from_dict(cls, d: Any) -> "Zone":
        if not isinstance(d, Mapping):
            raise ValueError("zone must be an object with 'shape' and 'points'")
        shape = d.get("shape")
        if shape not in SHAPES:
            raise ValueError(f"zone shape must be one of {SHAPES}, got {shape!r}")
        raw = d.get("points")
        if not isinstance(raw, (list, tuple)):
            raise ValueError("zone points must be a list of [x, y]")
        pts = []
        for p in raw:
            try:
                x, y = float(p[0]), float(p[1])
                if len(p) != 2:
                    raise ValueError
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"bad zone point {p!r}") from None
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"zone point {p!r} is not finite")
            pts.append((x, y))
        if shape == "polygon":
            if len(pts) < 3:
                raise ValueError("a polygon zone needs at least 3 points")
        elif shape == "ellipse" and len(pts) >= LIVE_ALERT_ELLIPSE_MIN_POINTS:
            pts = fit_ellipse(pts)
        elif shape == "ellipse" and len(pts) != 2:
            raise ValueError(
                "an ellipse zone needs at least "
                f"{LIVE_ALERT_ELLIPSE_MIN_POINTS} points around its edge"
            )
        elif len(pts) != 2:
            raise ValueError(f"a {shape} zone needs exactly 2 points")
        return cls(shape, tuple(pts))

    def to_dict(self) -> dict:
        return {"shape": self.shape, "points": [list(p) for p in self.points]}

    def contains(self, x: float, y: float) -> bool:
        if self.shape == "polygon":
            inside = False
            n = len(self.points)
            for i in range(n):
                x1, y1 = self.points[i]
                x2, y2 = self.points[(i + 1) % n]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
            return inside
        (xa, ya), (xb, yb) = self.points
        if self.shape == "rect":
            return min(xa, xb) <= x <= max(xa, xb) and min(ya, yb) <= y <= max(ya, yb)
        rx, ry = abs(xb - xa) / 2, abs(yb - ya) / 2
        if rx == 0 or ry == 0:
            return False
        cx, cy = (xa + xb) / 2, (ya + yb) / 2
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0

    def outline(self, n: int = 72, per_edge: int = 20) -> list[tuple[float, float]]:
        """Points along the edge: *n* round an ellipse, *per_edge* per side."""
        if self.shape == "ellipse":
            (xa, ya), (xb, yb) = self.points
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            rx, ry = abs(xb - xa) / 2, abs(yb - ya) / 2
            return [
                (
                    cx + rx * math.cos(2 * math.pi * k / n),
                    cy + ry * math.sin(2 * math.pi * k / n),
                )
                for k in range(n)
            ]
        if self.shape == "rect":
            (xa, ya), (xb, yb) = self.points
            corners = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        else:
            corners = list(self.points)
        out = []
        for i, (x1, y1) in enumerate(corners):
            x2, y2 = corners[(i + 1) % len(corners)]
            out += [
                (x1 + (x2 - x1) * k / per_edge, y1 + (y2 - y1) * k / per_edge)
                for k in range(per_edge)
            ]
        return out

    def inside(self, other: "Zone") -> bool:
        """Is this whole zone inside *other* (checked along its edge)?"""
        return all(other.contains(x, y) for x, y in self.outline())


class Zones(NamedTuple):
    """Several alert zones acting as one: a tag in any of them counts."""

    parts: tuple[Zone, ...]

    @classmethod
    def from_list(cls, items: Any) -> "Zones":
        if not isinstance(items, (list, tuple)) or not items:
            raise ValueError("zones must be a non-empty list of zones")
        return cls(tuple(Zone.from_dict(d) for d in items))

    def contains(self, x: float, y: float) -> bool:
        return any(z.contains(x, y) for z in self.parts)

    def inside(self, other: Optional[Zone]) -> bool:
        return other is None or all(z.inside(other) for z in self.parts)

    def to_list(self) -> list[dict]:
        return [z.to_dict() for z in self.parts]


def fit_ellipse(
    pts: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Fit an upright ellipse through points clicked around its edge.

    Least squares on ``A u² + C v² + D u + E v = 1`` with the points
    centred on their mean (the mean of points around an edge is inside,
    so the constant cannot be zero), which is exact for four points and
    a best fit for more.  Returns the two bounding-box corners the zone
    stores.  Raises ``ValueError`` when the points do not outline an
    ellipse (bunched on one side, or on a line).
    """
    import numpy as np

    xy = np.asarray(pts, dtype=float)
    mean = xy.mean(axis=0)
    scale = float(np.abs(xy - mean).max())
    if scale == 0:
        raise ValueError("the ellipse points are all in one place")
    u, v = ((xy - mean) / scale).T
    design = np.column_stack([u * u, v * v, u, v])
    coef, _, rank, _ = np.linalg.lstsq(design, np.ones(len(u)), rcond=None)
    a2, c2, d, e = coef
    if rank < 4 or a2 <= 0 or c2 <= 0:
        raise ValueError(
            "those points do not outline an ellipse — click points spread "
            "all around the edge"
        )
    u0, v0 = -d / (2 * a2), -e / (2 * c2)
    rhs = 1 + a2 * u0 * u0 + c2 * v0 * v0
    rx, ry = math.sqrt(rhs / a2) * scale, math.sqrt(rhs / c2) * scale
    cx, cy = float(mean[0] + u0 * scale), float(mean[1] + v0 * scale)
    return [(cx - rx, cy - ry), (cx + rx, cy + ry)]


def parse_ids(text: str) -> frozenset[int]:
    """Comma/space separated ints and ``a-b`` ranges; ``""`` is empty."""
    out: set[int] = set()
    for tok in text.replace(",", " ").split():
        try:
            if "-" in tok:
                a, b = tok.split("-")
                lo, hi = int(a), int(b)
                if lo > hi or hi - lo >= LIVE_ALERT_MAX_ID_RANGE:
                    raise ValueError
                out.update(range(lo, hi + 1))
            else:
                out.add(int(tok))
        except ValueError:
            raise ValueError(f"cannot read {tok!r} as a tag id or range") from None
    return frozenset(out)


class AlertSettings(NamedTuple):
    enabled: bool
    dwell_s: float
    rearm: str
    rearm_empty_s: float
    fill_min_conf: float
    rearm_box_conf: float
    ids: frozenset
    channel: str

    @classmethod
    def defaults(cls) -> "AlertSettings":
        return cls(
            False,
            LIVE_ALERT_DWELL_S,
            LIVE_ALERT_REARM,
            LIVE_ALERT_REARM_EMPTY_S,
            LIVE_ALERT_FILL_MIN_CONF,
            LIVE_ALERT_REARM_BOX_CONF,
            frozenset(),
            LIVE_ALERT_CHANNEL,
        )

    def validated(self, changes: Mapping[str, Any]) -> "AlertSettings":
        """A copy with ``changes`` applied; ``ValueError`` on any bad value."""
        unknown = set(changes) - set(self._fields)
        if unknown:
            raise ValueError(f"unknown alert setting {sorted(unknown)[0]!r}")
        new = dict(self._asdict())
        ranges = {
            "dwell_s": (0.1, 3600.0),
            "rearm_empty_s": (1.0, 86400.0),
            "fill_min_conf": (0.0, 1.0),
            "rearm_box_conf": (0.0, 1.0),
        }
        for key, val in changes.items():
            if key == "enabled":
                if not isinstance(val, bool):
                    raise ValueError("enabled must be true or false")
            elif key in ranges:
                lo, hi = ranges[key]
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    raise ValueError(f"{key} must be a number") from None
                if not lo <= val <= hi:
                    raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
            elif key == "rearm":
                if val not in LIVE_ALERT_REARM_CHOICES:
                    raise ValueError(f"rearm must be one of {LIVE_ALERT_REARM_CHOICES}")
            elif key == "ids":
                if isinstance(val, str):
                    val = parse_ids(val)
                elif isinstance(val, (list, tuple, set, frozenset)):
                    try:
                        val = frozenset(int(i) for i in val)
                    except (TypeError, ValueError):
                        raise ValueError("ids must be integers") from None
                else:
                    raise ValueError("ids must be text or a list")
            elif key == "channel":
                if not isinstance(val, str):
                    raise ValueError("channel must be text")
                val = val.strip()
            new[key] = val
        return AlertSettings(**new)


class Fire(NamedTuple):
    frame: int
    t: float
    tag: str
    #: ``"decoded"``, ``"classified"`` or ``"yolo"``: how the last counted
    #: frame was seen.
    source: str
    dwell_s: float


def _order(tag: str) -> tuple[float, str]:
    try:
        return (float(int(tag)), tag)
    except ValueError:
        return (math.inf, tag)


class DwellAlert:
    """Per-tag dwell timers for one zone, plus the armed/fired state."""

    def __init__(self) -> None:
        self.armed = True
        #: Seconds counted so far, per tag key, for tags that have some.
        self.timers: dict[str, float] = {}
        #: True on the one ``step`` that re-armed itself (auto mode).
        self.auto_rearmed = False
        self._sources: dict[str, str] = {}
        self._prev_t: Optional[float] = None
        self._empty_since: Optional[float] = None

    def rearm(self) -> None:
        self.armed = True
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timers = {}
        self._sources = {}
        self._prev_t = None
        self._empty_since = None

    def step(
        self,
        frame: int,
        t: float,
        positions: Mapping[str, Any],
        box_confs_in_zone: Sequence[float],
        zone: "Zone | Zones",
        settings: AlertSettings,
    ) -> Optional[Fire]:
        self.auto_rearmed = False
        prev = self._prev_t
        self._prev_t = t
        dt = 0.0 if prev is None else min(max(t - prev, 0.0), LIVE_ALERT_MAX_STEP_S)

        if not self.armed:
            self._watch_empty(t, positions, box_confs_in_zone, zone, settings)
            return None

        ids = settings.ids
        counting: dict[str, str] = {}
        for tag, p in positions.items():
            if ids:
                try:
                    if int(tag) not in ids:
                        continue
                except ValueError:
                    continue
            if not zone.contains(p.x, p.y):
                continue
            if p.source in ("decoded", "classified"):
                # A classifier read counts like a decode: both name the tag
                # from this frame's own pixels.
                counting[tag] = p.source
            elif (
                p.source == "yolo"
                and getattr(p, "unambiguous", False)
                and (getattr(p, "box_conf", None) or 0.0) >= settings.fill_min_conf
            ):
                counting[tag] = "yolo"
            else:
                # inside but not read well enough: pause, keep the timer
                counting[tag] = ""
        # outside or absent: drop the timer
        new_timers: dict[str, float] = {}
        for tag, how in counting.items():
            cur = self.timers.get(tag, 0.0)
            if how:
                cur += dt
                self._sources[tag] = how
            if cur > 0.0 or how:
                new_timers[tag] = cur
        self.timers = new_timers
        self._sources = {k: v for k, v in self._sources.items() if k in new_timers}

        due = [
            tag
            for tag, sec in new_timers.items()
            if sec >= settings.dwell_s - _EPS and counting[tag]
        ]
        if not due:
            return None
        tag = min(due, key=_order)
        fire = Fire(frame, t, tag, self._sources.get(tag, "decoded"), new_timers[tag])
        self.armed = False
        self.timers = {}
        self._sources = {}
        self._empty_since = None
        return fire

    def _watch_empty(
        self,
        t: float,
        positions: Mapping[str, Any],
        box_confs_in_zone: Sequence[float],
        zone: "Zone | Zones",
        settings: AlertSettings,
    ) -> None:
        if settings.rearm != "auto":
            return
        occupied = any(zone.contains(p.x, p.y) for p in positions.values()) or any(
            c >= settings.rearm_box_conf for c in box_confs_in_zone
        )
        if occupied:
            self._empty_since = None
            return
        if self._empty_since is None:
            self._empty_since = t
        if t - self._empty_since >= settings.rearm_empty_s - _EPS:
            self.armed = True
            self.auto_rearmed = True
            self.reset_timers()
