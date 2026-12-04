"""Unit tests for yoto.fill_unreadable -- the unreadable-tag search."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from yoto.constants import (
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_FRAME,
    PLACEHOLDER_TAG_ID_BASE,
)
from yoto.fill_unreadable import (
    _drop_round_trips,
    find_unreadable_tracks,
    write_unreadable_tracks,
)

#: Toy family: 8 bits.  The search never reads codes; the codebook only
#: feeds the nearest-codeword hint.
CODEBOOK = np.array(
    [[0] * 8, [1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]],
    dtype=np.float32,
)
NBITS = CODEBOOK.shape[1]
#: Tag side, px: same-animal radius 25, speed bound 30 px/frame, search
#: radius 40.
SIDE = 20.0


class _Scene:
    """Tracked tags (decoded cells) and undecoded boxes with logits."""

    def __init__(self, n_frames: int) -> None:
        self.n = n_frames
        self.cells: dict[int, dict[int, tuple[float, float]]] = {}
        self.boxes: list[tuple[int, float, float, float, Any, float]] = []

    def decode(self, tag: int, frames: range, x: float, y: float = 0.0) -> _Scene:
        for f in frames:
            self.cells.setdefault(tag, {})[f] = (x, y)
        return self

    def boxes_along(
        self,
        frames: range,
        x0: float,
        step: float = 0.0,
        y: float = 500.0,
        presence: float = 20.0,
        bit: Any = 0.1,
        margin: float = 0.2,
    ) -> _Scene:
        """One box per frame; silent and tag-like unless told otherwise.

        *bit* is one logit for every bit, or one per bit (a faint code).
        """
        for k, f in enumerate(frames):
            self.boxes.append((f, x0 + step * k, y, presence, bit, margin))
        return self

    def run(self, n_missing: int = 1) -> tuple[list[Any], dict[str, int]]:
        df, und, logits, margins = self.build()
        return find_unreadable_tracks(
            df,
            np.array(sorted(self.cells)),
            und,
            clf_logits=logits,
            clf_codebook=CODEBOOK,
            margins=margins,
            n_missing=n_missing,
            tag_size_px=SIDE,
            dist_max=2 * SIDE,
            max_misses=10,
            min_margin=2.0,
            same_animal_frac=1.25,
            max_speed_frac=1.5,
        )

    def build(self) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        data: dict[tuple[Any, str], list[Any]] = {(COL_FRAME, ""): list(range(self.n))}
        for t, cells in sorted(self.cells.items()):
            data[(t, COL_CENTER_X)] = [
                cells.get(f, (np.nan,))[0] for f in range(self.n)
            ]
            data[(t, COL_CENTER_Y)] = [
                cells.get(f, (np.nan, np.nan))[1] for f in range(self.n)
            ]
            data[(t, COL_ASS_TYPE)] = [
                ASS_TYPE_ORIGINAL if f in cells else ASS_TYPE_NONE
                for f in range(self.n)
            ]
        df = pd.DataFrame(data)
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        df = df.set_index(COL_FRAME)
        und = pd.DataFrame(
            [(f, x, y) for f, x, y, *_ in self.boxes],
            columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y],
        ).set_index(COL_FRAME)
        logits = np.zeros((len(self.boxes), NBITS + 1), dtype=np.float32)
        margins = np.zeros(len(self.boxes), dtype=np.float32)
        for k, (_f, _x, _y, presence, bit, margin) in enumerate(self.boxes):
            logits[k, :NBITS] = bit
            logits[k, NBITS] = presence
            margins[k] = margin
        return df, und, logits, margins


def _faint(word: int) -> np.ndarray:
    """Silent bit logits whose signs spell codeword *word*."""
    return np.where(CODEBOOK[word] > 0.5, 0.3, -0.3)


def _scene(n: int = 400) -> _Scene:
    # Tag 1 is decoded everywhere, far away: it gives the reach table data.
    return _Scene(n).decode(1, range(n), x=3000.0)


class TestFinding:
    """A silent, tag-like animal becomes one placeholder track."""

    def test_a_silent_walker_is_found(self) -> None:
        tracks, counts = _scene().boxes_along(range(400), x0=100.0, step=0.5).run()
        (tr,) = tracks
        assert tr.tag_id == PLACEHOLDER_TAG_ID_BASE
        assert len(tr.pos) == 400
        assert counts["unreadable_tracks"] == 1

    def test_nothing_is_searched_when_no_id_is_missing(self) -> None:
        tracks, _ = _scene().boxes_along(range(400), x0=100.0, step=0.5).run(0)
        assert tracks == []

    def test_a_resting_ant_split_over_tracklets_is_kept(self) -> None:
        # A 15-frame hole (beyond 10 misses) splits the rest in two; the spot
        # is busy only during that one stay, so it is no fixed object.
        sc = _scene().boxes_along(range(0, 200), x0=700.0)
        sc.boxes_along(range(215, 400), x0=700.0)
        (tr,) = sc.run()[0]
        assert len(tr.pos) == 385

    def test_a_rest_out_of_view_for_seconds_is_bridged(self) -> None:
        # YOLO loses the resting ant for 89 frames; she comes back in place.
        sc = _scene().boxes_along(range(0, 200), x0=700.0)
        sc.boxes_along(range(290, 400), x0=702.0)
        (tr,) = sc.run()[0]
        assert len(tr.pos) == 310

    def test_at_most_the_missing_number_and_never_on_one_animal(self) -> None:
        sc = _scene().boxes_along(range(400), x0=100.0, step=0.5)
        sc.boxes_along(range(400), x0=1500.0, step=-0.5)
        assert len(sc.run(1)[0]) == 1
        two = sc.run(2)[0]
        assert [t.tag_id for t in two] == [
            PLACEHOLDER_TAG_ID_BASE,
            PLACEHOLDER_TAG_ID_BASE + 1,
        ]
        assert not set(two[0].box.tolist()) & set(two[1].box.tolist())


class TestRefusing:
    """What looks like a tag but is not the missing one."""

    def test_legible_boxes_are_not_unreadable(self) -> None:
        sc = _scene().boxes_along(range(400), x0=100.0, step=0.5, margin=5.0)
        assert sc.run()[0] == []

    def test_loud_bits_are_not_silent(self) -> None:
        sc = _scene().boxes_along(range(400), x0=100.0, step=0.5, bit=5.0)
        assert sc.run()[0] == []

    def test_boxes_that_do_not_look_like_a_tag_start_nothing(self) -> None:
        sc = _scene().boxes_along(range(400), x0=100.0, step=0.5, presence=8.0)
        assert sc.run()[0] == []

    def test_a_fixed_spot_coming_back_is_refused(self) -> None:
        # Ten separate 60-frame visits to one point, 120 frames apart.
        sc = _scene(1800)
        for v in range(10):
            sc.boxes_along(range(v * 180, v * 180 + 60), x0=500.0)
        tracks, counts = sc.run()
        assert tracks == []
        assert counts["unreadable_fixed_spots"] > 0

    def test_a_tracked_tag_in_a_gap_could_be_it(self) -> None:
        # Tag 2 vanishes at frame 199; silent boxes start where it was, six
        # frames later -- they are tag 2's own gap, not a new animal.
        sc = _scene().decode(2, range(200), x=300.0, y=500.0)
        sc.boxes_along(range(205, 400), x0=300.0, step=0.5)
        tracks, counts = sc.run()
        assert tracks == []
        assert counts["unreadable_ambiguous"] == 1


class TestSignatureLinks:
    """Across a gap too long for position alone, the faint code decides."""

    @staticmethod
    def _two_pieces(second_word: int) -> _Scene:
        # A decoded tag walking 1 px/frame makes 300 px reachable in 300
        # frames; the two pieces are 200 px and 300 frames apart.
        sc = _Scene(700)
        sc.cells[1] = {f: (3000.0, float(f)) for f in range(700)}
        sc.boxes_along(range(0, 151), x0=100.0, bit=_faint(1))
        return sc.boxes_along(range(451, 602), x0=300.0, bit=_faint(second_word))

    def test_same_faint_code_is_linked(self) -> None:
        (tr,) = self._two_pieces(1).run()[0]
        assert len(tr.pos) == 302
        assert tr.nearest_id == 1

    def test_another_code_is_not(self) -> None:
        # Codeword 2 is 8 bits from codeword 1.
        (tr,) = self._two_pieces(2).run()[0]
        assert len(tr.pos) == 151


class TestRoundTrips:
    """A piece the track jumps out to and straight back from goes."""

    @staticmethod
    def _track(xs: list[tuple[range, float]]) -> tuple[dict[int, int], np.ndarray]:
        track: dict[int, int] = {}
        bx: list[float] = []
        for frames, x in xs:
            for f in frames:
                track[f] = len(bx)
                bx.append(x)
        return track, np.array(bx)

    def test_out_and_back_is_dropped(self) -> None:
        track, bx = self._track([(range(50), 0.0), (range(60, 70), 500.0)])
        track2, bx2 = self._track(
            [(range(50), 0.0), (range(60, 70), 500.0), (range(80, 130), 2.0)]
        )
        _drop_round_trips(track2, bx2, np.zeros_like(bx2), 2 * SIDE, 1.25 * SIDE)
        assert sorted(track2) == [*range(50), *range(80, 130)]
        # Without the way back, the move is real and stays.
        _drop_round_trips(track, bx, np.zeros_like(bx), 2 * SIDE, 1.25 * SIDE)
        assert len(track) == 60

    def test_boxes_on_a_tracked_tag_are_not_free(self) -> None:
        sc = _scene().decode(2, range(400), x=300.0, y=500.0)
        sc.boxes_along(range(400), x0=305.0)
        assert sc.run()[0] == []


def test_writing_adds_a_column_of_fills() -> None:
    sc = _scene().boxes_along(range(400), x0=100.0, step=0.5)
    df, und, _lg, _m = sc.build()
    tracks, _ = sc.run()
    out, ids = write_unreadable_tracks(df, np.array([1]), tracks, und)
    assert list(ids) == [1, PLACEHOLDER_TAG_ID_BASE]
    col = out[PLACEHOLDER_TAG_ID_BASE]
    assert (col[COL_ASS_TYPE] == ASS_TYPE_YOLO_INFERRED).sum() == 400
    assert col[COL_CENTER_X].iloc[10] == 105.0
