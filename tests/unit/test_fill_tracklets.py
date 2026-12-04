"""Unit tests for yoto.fill_tracklets -- the classifier's tracklet registry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from yoto.cleaning import _build_box_lookup
from yoto.constants import (
    ASS_TYPE_INTERPOLATED,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_FRAME,
)
from yoto.fill_tracklets import (
    REASON_CHAIN,
    REASON_TRAJECTORY,
    FillTracklet,
    _Board,
    _Ctx,
    _vouches,
    guard_interpolation,
    run_registry_fill,
    tracklets_from_claims,
)

#: A toy family: 8 bits, codewords at least 4 apart.  What is under test is
#: the registry's logic, not the family geometry.
CODEBOOK = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],  # tag 1
        [0, 0, 0, 0, 1, 1, 1, 1],  # tag 2
        [1, 1, 0, 0, 1, 1, 0, 0],  # tag 3
    ],
    dtype=np.float32,
)
NBITS = CODEBOOK.shape[1]
ORIG, FILL, INTERP = (
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    ASS_TYPE_INTERPOLATED,
)

#: Tag side, px.  Search radius 2 sides = 40, speed bound 1.5 sides = 30 px
#: per frame, same-animal radius 1.25 sides = 25 px.
SIDE = 20.0


class _Scene:
    """A tracking table, its undecoded boxes, and what the classifier read.

    Tags start empty; ``decode`` adds ORIGINAL cells and ``box`` adds an
    undecoded YOLO box reading as a codebook row (``None`` = illegible).
    """

    def __init__(self, n_frames: int, tags: tuple[int, ...] = (1, 2)) -> None:
        self.n = n_frames
        self.tags = tags
        self.cells: dict[int, dict[int, tuple[float, float]]] = {t: {} for t in tags}
        self.boxes: list[tuple[int, float, float, int | None]] = []

    def decode(self, tag: int, frame: int, x: float, y: float = 0.0) -> _Scene:
        self.cells[tag][frame] = (x, y)
        return self

    def box(
        self, frame: int, x: float, y: float = 0.0, reads: int | None = 1
    ) -> _Scene:
        self.boxes.append((frame, x, y, reads))
        return self

    def walk(
        self, f0: int, f1: int, reads: int | None, x0: float = 10.0, step: float = 10.0
    ) -> _Scene:
        """Boxes at frames f0..f1 inclusive, moving *step* px per frame."""
        for f in range(f0, f1 + 1):
            self.box(f, x0 + step * (f - f0), 0.0, reads)
        return self

    def build(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        data: dict[tuple[Any, str], list[Any]] = {(COL_FRAME, ""): list(range(self.n))}
        for t in self.tags:
            xs = [self.cells[t].get(f, (np.nan, np.nan))[0] for f in range(self.n)]
            ys = [self.cells[t].get(f, (np.nan, np.nan))[1] for f in range(self.n)]
            data[(t, COL_CENTER_X)] = xs
            data[(t, COL_CENTER_Y)] = ys
            data[(t, COL_ASS_TYPE)] = [
                ASS_TYPE_ORIGINAL if f in self.cells[t] else ASS_TYPE_NONE
                for f in range(self.n)
            ]
        df = pd.DataFrame(data)
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        df = df.set_index(COL_FRAME)

        und = pd.DataFrame(
            [(f, x, y) for f, x, y, _ in self.boxes],
            columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y],
        ).set_index(COL_FRAME)
        logits = np.zeros((len(self.boxes), NBITS + 1), dtype=np.float32)
        margins = np.zeros(len(self.boxes), dtype=np.float32)
        for k, (_f, _x, _y, reads) in enumerate(self.boxes):
            if reads is None:
                margins[k] = 0.2
                continue
            logits[k, :NBITS] = np.where(CODEBOOK[reads] > 0.5, 5.0, -5.0)
            margins[k] = 5.0
        kw = dict(
            undecoded_df=und,
            by_frame=_build_box_lookup(und),
            clf_logits=logits,
            clf_codebook=CODEBOOK,
            margins=margins,
        )
        return df, kw


def _run(scene: _Scene, **over: Any) -> tuple[pd.DataFrame, Any]:
    df, kw = scene.build()
    params: dict[str, Any] = dict(
        tag_size_px=SIDE,
        tag_size_multiplier=2.0,
        max_consecutive_misses=10,
        yolo_fill_limit=0,
        max_move_px=12.0,
        min_run=10,
        max_hamming=1,
        min_support=5,
        min_margin=2.0,
        window=5,
        max_rounds=4,
        same_animal_frac=1.25,
        max_speed_frac=1.5,
    )
    params.update(over)
    ids = np.array(sorted(scene.tags))
    res = run_registry_fill(df, ids, **kw, **params)
    return df, res


def _filled(df: pd.DataFrame, tag: int) -> list[int]:
    return [int(f) for f in df.index[df[(tag, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED]]


class TestIdentity:
    """What the classifier's read does to a chain of boxes."""

    def test_a_run_reading_as_its_own_tag_is_kept_and_verified(self) -> None:
        df, res = _run(_Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=1))
        assert _filled(df, 1) == list(range(1, 31))
        assert res.counts["fill_cells_unverified"] == 0
        assert res.counts["clf_cells_reassigned"] == 0

    def test_a_run_reading_as_another_tag_is_handed_to_it(self) -> None:
        df, res = _run(_Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=2))
        assert _filled(df, 1) == []
        assert _filled(df, 2) == list(range(1, 31))
        assert df.loc[1, (2, COL_CENTER_X)] == 10.0
        assert res.counts["clf_cells_reassigned"] == 30

    def test_only_the_wrong_half_of_a_switching_run_moves(self) -> None:
        # Right ant for 30 frames, then the wrong one: the correct half must
        # survive, and the cut sits exactly between the two reads.
        scene = _Scene(62).decode(1, 0, 0.0).walk(1, 30, reads=1)
        scene.walk(31, 60, reads=2, x0=310.0)
        df, res = _run(scene)
        assert _filled(df, 1) == list(range(1, 31))
        assert _filled(df, 2) == list(range(31, 61))
        assert res.counts["fill_cuts_classifier"] >= 1

    def test_a_stretch_naming_an_untracked_tag_is_noted_not_written(self) -> None:
        # Tag 3 is not a column: creating a tag is not the registry's call.
        df, res = _run(_Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=3))
        assert _filled(df, 1) == [] and _filled(df, 2) == []
        assert len(res.candidates) == 1
        assert res.candidates[0]["tag_id"] == 3
        assert res.candidates[0]["source_tag"] == 1

    def test_illegible_frames_cannot_convict(self) -> None:
        # An ant walking on its side: no read, so the chain's own tag keeps
        # the fill -- it joins that tag's decode -- but it is counted unread.
        df, res = _run(_Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=None))
        assert _filled(df, 1) == list(range(1, 31))
        assert _filled(df, 2) == []
        assert res.counts["fill_cells_unverified"] == 30

    def test_short_runs_get_no_verdict(self) -> None:
        # Five boxes are too few to hand the run to tag 2, but they all read
        # as 2, so they are not tag 1 either (210 on 231's ant, f13955).
        df, res = _run(_Scene(8).decode(1, 0, 0.0).walk(1, 5, reads=2))
        assert _filled(df, 1) == []
        assert _filled(df, 2) == []
        assert res.counts["fill_cells_dropped_misread"] == 5

    def test_a_short_unread_run_is_still_kept(self) -> None:
        df, _ = _run(_Scene(8).decode(1, 0, 0.0).walk(1, 5, reads=None))
        assert _filled(df, 1) == list(range(1, 6))

    def test_decodes_are_never_touched(self) -> None:
        df, _ = _run(_Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=2))
        assert df.loc[0, (1, COL_ASS_TYPE)] == ASS_TYPE_ORIGINAL
        assert df.loc[0, (1, COL_CENTER_X)] == 0.0


class TestTrajectory:
    """The speed bound, inside a tracklet and at its seams."""

    def test_a_step_faster_than_an_ant_cuts_and_the_far_side_is_dropped(
        self,
    ) -> None:
        # 35 px in one frame: inside the 40 px search radius, so the chain
        # follows it, but over the 30 px/frame bound.  Unread, so the piece
        # beyond the cut has nothing vouching for it.
        scene = _Scene(32).decode(1, 0, 0.0).walk(1, 15, reads=None)
        scene.walk(16, 30, reads=None, x0=185.0)
        df, res = _run(scene)
        assert _filled(df, 1) == list(range(1, 16))
        assert res.counts["fill_cuts_trajectory"] >= 1
        assert res.counts["fill_cells_dropped_continuity"] == 15

    def test_a_read_tracklet_is_kept_beyond_a_cut_when_it_reads_true(
        self,
    ) -> None:
        # The same hop, but every box reads as tag 1: the far piece carries
        # its own evidence and needs no neighbour to vouch for it.
        scene = _Scene(32).decode(1, 0, 0.0).walk(1, 15, reads=1)
        scene.walk(16, 30, reads=1, x0=185.0)
        df, _ = _run(scene)
        assert set(range(1, 16)) <= set(_filled(df, 1))


class TestUnreadExtensions:
    """A verdict covers what was read, not the unread frames past it."""

    def test_an_unread_tail_cannot_beat_the_real_tags_read(self) -> None:
        # Tag 1's chain reads as tag 2 for 20 frames, then slides onto an
        # untagged neighbour (illegible) for 20 more.  Tag 2's own chain,
        # read on its real tag 60 px away, arrives at frame 31.  The tail
        # must lose to the read -- before, it took tag 2's slot and the
        # real track was dropped.
        scene = _Scene(52).decode(1, 0, 0.0).decode(2, 51, 510.0, 60.0)
        scene.walk(1, 20, reads=2)
        scene.walk(21, 40, reads=None, x0=210.0)
        for f in range(31, 51):
            scene.box(f, 310.0 + 10.0 * (f - 31), 60.0, reads=2)
        df, _res = _run(scene)
        assert _filled(df, 2) == [*range(1, 21), *range(31, 51)]
        assert _filled(df, 1) == []

    def test_an_unread_tail_with_no_rival_is_kept(self) -> None:
        # The same tail, alone: nothing contradicts it, so it stays with the
        # tag its read core went to, counted unread.
        scene = _Scene(42).decode(1, 0, 0.0)
        scene.walk(1, 20, reads=2)
        scene.walk(21, 40, reads=None, x0=210.0)
        df, res = _run(scene)
        assert _filled(df, 2) == list(range(1, 41))
        assert res.counts["fill_cells_unverified"] == 20


class TestConflicts:
    """Placement against decodes and against other tracklets."""

    def test_two_chains_wanting_one_box_settle_on_the_read(self) -> None:
        # Tag 1 chains forward from its decode, tag 2 backward from its own,
        # over the same boxes.  The boxes read as tag 1, so tag 2's claim
        # loses every frame.
        scene = _Scene(32).decode(1, 0, 0.0).decode(2, 31, 310.0)
        scene.walk(1, 30, reads=1)
        df, res = _run(scene)
        assert _filled(df, 1) == list(range(1, 31))
        assert _filled(df, 2) == []
        assert res.counts["fill_cells_dropped_conflict"] == 30

    def test_frames_duplicating_the_named_tags_decode_are_dropped(self) -> None:
        # Tag 2 is decoded over frames 10-12 right where the boxes are: the
        # boxes there are the same animal, seen twice.
        scene = _Scene(32).decode(1, 0, 0.0)
        for f in (10, 11, 12):
            scene.decode(2, f, 10.0 * f, 3.0)
        scene.walk(1, 30, reads=2)
        df, res = _run(scene)
        assert _filled(df, 2) == [*range(1, 10), *range(13, 31)]
        assert (df.loc[10:12, (2, COL_ASS_TYPE)] == ASS_TYPE_ORIGINAL).all()
        assert res.counts["fill_cells_dropped_decode"] == 3

    def test_a_read_contradicted_by_a_decode_is_discarded(self) -> None:
        # The boxes read as tag 2, but tag 2 is decoded far away at frame
        # 10.  The decode wins; the cells stay with the chain that built them.
        scene = _Scene(32).decode(1, 0, 0.0).decode(2, 10, 5000.0, 5000.0)
        scene.walk(1, 30, reads=2)
        df, res = _run(scene)
        assert _filled(df, 1) == list(range(1, 31))
        assert _filled(df, 2) == []
        assert res.counts["fill_cells_unverified"] == 30

    def test_no_two_tags_end_on_one_animal(self) -> None:
        # Tag 2 is decoded 5 px from tag 1's chain at every frame: one
        # animal, two ids.  The decode wins those frames.
        scene = _Scene(32, tags=(1, 2)).decode(1, 0, 0.0)
        for f in range(1, 31):
            scene.decode(2, f, 10.0 * f + 5.0, 0.0)
        scene.walk(1, 30, reads=None)
        df, res = _run(scene)
        assert _filled(df, 1) == []
        assert res.counts["fill_cells_dropped_same_animal"] == 30


class TestTrackletsFromClaims:
    """One tracklet per chain life."""

    @staticmethod
    def _claims(frames: list[int]) -> list[dict[str, Any]]:
        return [
            {"frame_idx": f, "frame": f, "box_id": 100 + f, "tag_idx": 0, "pass": "fwd"}
            for f in frames
        ]

    def test_misses_inside_the_tolerance_stay_one_tracklet(self) -> None:
        t = np.full((20, 1), ASS_TYPE_NONE)
        for f in (1, 2, 3, 5):
            t[f, 0] = ASS_TYPE_YOLO_INFERRED
        (tr,) = tracklets_from_claims(self._claims([1, 2, 3, 5]), t, max_misses=10)
        assert tr.start == 1 and tr.stop == 6
        assert list(tr.box_ids) == [101, 102, 103, -1, 105]

    def test_a_decode_between_two_claims_splits_them(self) -> None:
        # The decode refreshes the chain's anchor, so the anchor may jump
        # there: what follows is a new chain life.
        t = np.full((20, 1), ASS_TYPE_NONE)
        for f in (1, 2, 8):
            t[f, 0] = ASS_TYPE_YOLO_INFERRED
        t[5, 0] = ASS_TYPE_ORIGINAL
        out = tracklets_from_claims(self._claims([1, 2, 8]), t, max_misses=10)
        assert [(tr.start, tr.stop) for tr in out] == [(1, 3), (8, 9)]

    def test_too_many_misses_splits(self) -> None:
        t = np.full((40, 1), ASS_TYPE_NONE)
        for f in (1, 20):
            t[f, 0] = ASS_TYPE_YOLO_INFERRED
        out = tracklets_from_claims(self._claims([1, 20]), t, max_misses=10)
        assert len(out) == 2


class TestVouches:
    """Which neighbours a piece with no read may lean on."""

    @staticmethod
    def _setup(neighbour: int, verified: bool) -> tuple[FillTracklet, _Board, _Ctx]:
        n = 30
        x = np.full((n, 1), np.nan)
        y = np.full((n, 1), np.nan)
        t = np.full((n, 1), ASS_TYPE_NONE, dtype=np.int64)
        x[:10, 0], y[:10, 0], t[:10, 0] = 10.0 * np.arange(10), 0.0, neighbour
        board = _Board(x, y, t, np.full((n, 1), verified))
        box_xy = np.array([[100.0 + 10 * k, 0.0] for k in range(10)])
        ctx = _Ctx(
            frames=np.arange(n),
            by_frame={},
            box_xy=box_xy,
            logits=np.zeros((10, NBITS + 1), dtype=np.float32),
            codeword=CODEBOOK > 0.5,
            margins=np.zeros(10, dtype=np.float32),
            id_list=np.array([1]),
            col_of={1: 0},
            dist_max=40.0,
            max_misses=10,
            fill_limit=0,
            max_move_px=12.0,
            min_run=10,
            max_hamming=1,
            min_support=5,
            min_margin=2.0,
            window=5,
            r_same=25.0,
            v_max=30.0,
        )
        tr = FillTracklet(1, 0, "fwd", 10, np.arange(10, dtype=np.int64))
        return tr, board, ctx

    def test_a_decode_vouches(self) -> None:
        tr, board, ctx = self._setup(ASS_TYPE_ORIGINAL, verified=False)
        assert _vouches(tr, 0, board, ctx, -1)

    def test_a_verified_fill_vouches(self) -> None:
        tr, board, ctx = self._setup(ASS_TYPE_YOLO_INFERRED, verified=True)
        assert _vouches(tr, 0, board, ctx, -1)

    def test_an_unverified_fill_does_not(self) -> None:
        # Otherwise trust would daisy-chain from one decode through any
        # number of unread pieces.
        tr, board, ctx = self._setup(ASS_TYPE_YOLO_INFERRED, verified=False)
        assert not _vouches(tr, 0, board, ctx, -1)

    def test_an_end_a_cut_made_does_not(self) -> None:
        tr, board, ctx = self._setup(ASS_TYPE_ORIGINAL, verified=False)
        tr.left_reason = REASON_TRAJECTORY
        assert not _vouches(tr, 0, board, ctx, -1)
        assert tr.right_reason == REASON_CHAIN

    def test_a_seam_faster_than_an_ant_does_not(self) -> None:
        tr, board, ctx = self._setup(ASS_TYPE_ORIGINAL, verified=False)
        ctx.box_xy[:, 0] += 500.0
        assert not _vouches(tr, 0, board, ctx, -1)


class TestGuardInterpolation:
    """Interpolated cells are guesses; the guard removes the bad ones."""

    @staticmethod
    def _table(cells: dict[int, list[tuple[float, float, int]]]) -> pd.DataFrame:
        n = max(len(v) for v in cells.values())
        data: dict[tuple[Any, str], list[Any]] = {(COL_FRAME, ""): list(range(n))}
        for tag, rows in cells.items():
            data[(tag, COL_CENTER_X)] = [r[0] for r in rows]
            data[(tag, COL_CENTER_Y)] = [r[1] for r in rows]
            data[(tag, COL_ASS_TYPE)] = [r[2] for r in rows]
        df = pd.DataFrame(data)
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        return df.set_index(COL_FRAME)

    def test_a_bridge_across_a_teleport_is_removed(self) -> None:
        # Two unrelated fills 600 px apart, joined by one interpolated cell:
        # the f9607 shape.
        rows = [
            (0.0, 0, FILL),
            (1.0, 0, FILL),
            (300.0, 0, INTERP),
            (600.0, 0, FILL),
            (601.0, 0, FILL),
        ]
        df = self._table({1: rows})
        out = guard_interpolation(df, np.array([1]), SIDE, 1.25, 1.5)
        assert out["fill_interp_removed_speed"] == 1
        assert df.loc[2, (1, COL_ASS_TYPE)] == ASS_TYPE_NONE
        assert np.isnan(df.loc[2, (1, COL_CENTER_X)])

    def test_a_slow_bridge_stays(self) -> None:
        df = self._table({1: [(0.0, 0, FILL), (5.0, 0, INTERP), (10.0, 0, FILL)]})
        out = guard_interpolation(df, np.array([1]), SIDE, 1.25, 1.5)
        assert out == {
            "fill_interp_removed_speed": 0,
            "fill_interp_removed_same_animal": 0,
        }
        assert df.loc[1, (1, COL_ASS_TYPE)] == ASS_TYPE_INTERPOLATED

    def test_a_guess_on_another_tags_evidence_is_removed(self) -> None:
        df = self._table(
            {
                1: [(0.0, 0, FILL), (10.0, 0, FILL), (20.0, 0, FILL)],
                2: [(21.0, 5, ORIG), (21.0, 5, INTERP), (21.0, 5, ORIG)],
            }
        )
        out = guard_interpolation(df, np.array([1, 2]), SIDE, 1.25, 1.5)
        assert out["fill_interp_removed_same_animal"] == 1
        assert df.loc[1, (2, COL_ASS_TYPE)] == ASS_TYPE_NONE
        assert df.loc[1, (1, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED

    def test_two_colliding_guesses_both_go(self) -> None:
        df = self._table(
            {
                3: [(100.0, 0, ORIG), (100.0, 0, INTERP), (100.0, 0, ORIG)],
                4: [(104.0, 0, ORIG), (104.0, 0, INTERP), (104.0, 0, ORIG)],
            }
        )
        out = guard_interpolation(df, np.array([3, 4]), SIDE, 1.25, 1.5)
        assert out["fill_interp_removed_same_animal"] == 2

    def test_no_measured_tag_size_means_no_guard(self) -> None:
        df = self._table({1: [(0.0, 0, FILL), (300.0, 0, INTERP), (600.0, 0, FILL)]})
        out = guard_interpolation(df, np.array([1]), float("inf"), 1.25, 1.5)
        assert sum(out.values()) == 0


@pytest.mark.parametrize("rounds", [1, 4])
def test_the_round_cap_is_respected(rounds: int) -> None:
    _df, res = _run(
        _Scene(32).decode(1, 0, 0.0).walk(1, 30, reads=1), max_rounds=rounds
    )
    assert 1 <= res.counts["fill_rounds_used"] <= rounds


class TestSeeding:
    """Chains grown from classifier reads, where no decode's chain reaches."""

    @staticmethod
    def _island(n_reads: int) -> _Scene:
        # Tag 1 is decoded at frame 0 only.  Frames 40-70 hold an ant far
        # from it (x = 1000+), out of any chain's reach; *n_reads* of its
        # boxes read legibly as tag 1, the rest are illegible.
        scene = _Scene(100).decode(1, 0, 0.0).decode(2, 0, 3000.0)
        for f in range(40, 71):
            scene.box(f, 1000.0 + 2.0 * (f - 40), reads=1 if f - 40 < n_reads else None)
        return scene

    def test_off_by_default(self) -> None:
        df, res = _run(self._island(3))
        assert _filled(df, 1) == []
        assert res.counts["fill_seeds"] == 0

    def test_a_read_island_becomes_the_tag(self) -> None:
        df, res = _run(self._island(3), seed_min_reads=1)
        assert _filled(df, 1) == list(range(40, 71))
        assert res.counts["fill_seeds"] == 3
        assert res.counts["fill_seeded_cells_assigned"] == 31
        assert _filled(df, 2) == []

    def test_too_few_reads_for_the_bar(self) -> None:
        df, _ = _run(self._island(3), seed_min_reads=5)
        assert _filled(df, 1) == []

    def test_no_seed_where_the_tag_already_has_a_position(self) -> None:
        # The same reads, but tag 1 is decoded on those frames elsewhere: a
        # tag cannot be in two places, so none of them seeds.
        scene = self._island(3)
        for f in range(40, 43):
            scene.decode(1, f, 500.0)
        df, res = _run(scene, seed_min_reads=1)
        assert res.counts["fill_seeds"] == 0
        assert not set(_filled(df, 1)) & set(range(43, 71))


class TestSeamTrim:
    """A read tracklet clears unread fills that block its seam; nothing else."""

    @staticmethod
    def _setup(verified: bool) -> tuple[FillTracklet, _Board, _Ctx]:
        n = 20
        x = np.full((n, 1), np.nan)
        y = np.zeros((n, 1))
        t = np.full((n, 1), ASS_TYPE_NONE, dtype=np.int64)
        x[0, 0], t[0, 0] = 0.0, ORIG
        x[9, 0], t[9, 0] = 0.0, FILL  # a fill 100 px from the tracklet
        ver = np.zeros((n, 1), dtype=bool)
        ver[9, 0] = verified
        board = _Board(x, y, t, ver)
        board.cell_box[(9, 0)] = 99
        board.box_owner[(9, 99)] = 1
        boxes = np.array([[100.0 + k, 0.0] for k in range(10)])
        ctx = _Ctx(
            frames=np.arange(n),
            by_frame={},
            box_xy=boxes,
            logits=np.zeros((10, NBITS + 1), np.float32),
            codeword=CODEBOOK > 0.5,
            margins=np.zeros(10, np.float32),
            id_list=np.array([1]),
            col_of={1: 0},
            dist_max=40.0,
            max_misses=10,
            fill_limit=0,
            max_move_px=12.0,
            min_run=10,
            max_hamming=1,
            min_support=5,
            min_margin=2.0,
            window=5,
            r_same=25.0,
            v_max=30.0,
        )
        tr = FillTracklet(7, 0, "fwd", 10, np.arange(10, dtype=np.int64), verdict=1)
        return tr, board, ctx

    def test_an_unread_neighbour_gives_way(self) -> None:
        from yoto.fill_tracklets import _seams_ok, _trim_for_seams, empty_counts

        tr, board, ctx = self._setup(verified=False)
        assert not _seams_ok(tr, 0, board, ctx)
        counts = empty_counts()
        _trim_for_seams(tr, 0, board, ctx, counts)
        assert board.t[9, 0] == ASS_TYPE_NONE and (9, 99) not in board.box_owner
        assert counts["fill_cells_trimmed_at_seam"] == 1
        assert _seams_ok(tr, 0, board, ctx)  # 100 px over 10 frames from f0

    def test_a_verified_neighbour_does_not(self) -> None:
        from yoto.fill_tracklets import _seams_ok, _trim_for_seams, empty_counts

        tr, board, ctx = self._setup(verified=True)
        _trim_for_seams(tr, 0, board, ctx, empty_counts())
        assert board.t[9, 0] == FILL
        assert not _seams_ok(tr, 0, board, ctx)
