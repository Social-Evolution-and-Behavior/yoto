"""AprilTag family codebooks and a bit-exact tag renderer.

A family's codebook -- its codes, bit coordinates and border widths -- lives
only in the decoder fork's C sources.  The installed ``apriltag`` extension
module decodes tags but cannot be asked what a tag looks like, so the families
are parsed once from a checkout of the fork and shipped as JSON alongside this
module.

``render`` is a port of ``apriltag_to_image()`` from ``apriltag.c``, not an
interpretation of it: a tag drawn here decodes back to its own id through the
real detector.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yoto._types import GrayImage

_RE_NAME = re.compile(r'strdup\("([^"]+)"\)')
_RE_REVERSED = re.compile(r"reversed_border = (\w+)")
_RE_CODE_INDEXED = re.compile(r"codes\[\d+\] = 0x([0-9a-fA-F]+)UL")
_RE_CODE_BLOCK = re.compile(r"codedata\[\d+\] = \{(.*?)\};", re.S)
_RE_HEX = re.compile(r"0x([0-9a-fA-F]+)UL")
_RE_BIT_X = re.compile(r"bit_x\[(\d+)\] = (-?\d+)")
_RE_BIT_Y = re.compile(r"bit_y\[(\d+)\] = (-?\d+)")


@dataclass(frozen=True)
class TagFamily:
    """A parsed AprilTag family: enough to draw any tag in it."""

    name: str
    nbits: int
    ncodes: int
    width_at_border: int
    total_width: int
    reversed_border: bool
    codes: tuple[int, ...]
    bit_x: tuple[int, ...]
    bit_y: tuple[int, ...]

    def render_cells(self, code_idx: int) -> GrayImage:
        """Draw tag ``code_idx`` at one pixel per cell.

        Port of ``apriltag_to_image()``.  Returns a
        ``(total_width, total_width)`` uint8 image, 0 or 255.
        """
        code = self.codes[code_idx]
        total = self.total_width
        img = np.zeros((total, total), np.uint8)

        white_width = self.width_at_border + (0 if self.reversed_border else 2)
        white_start = (total - white_width) // 2
        for i in range(white_width - 1):
            img[white_start, white_start + i] = 255
            img[white_start + i, total - 1 - white_start] = 255
            img[total - 1 - white_start, white_start + i + 1] = 255
            img[white_start + 1 + i, white_start] = 255

        border_start = (total - self.width_at_border) // 2
        for i in range(self.nbits):
            if code & (1 << (self.nbits - i - 1)):
                y = self.bit_y[i] + border_start
                x = self.bit_x[i] + border_start
                img[y, x] = 255
        return img

    def render(
        self,
        code_idx: int,
        px_per_cell: int = 10,
        quiet_cells: int = 2,
    ) -> GrayImage:
        """Upscaled tag with a white quiet zone, ready for the detector."""
        cells = self.render_cells(code_idx)
        img = np.kron(cells, np.ones((px_per_cell, px_per_cell), np.uint8))
        pad = quiet_cells * px_per_cell
        if pad == 0:
            return img
        return cv2.copyMakeBorder(
            img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
        )


def parse_family_source(path: str | Path) -> TagFamily:
    """Parse a family's ``.c`` source from the decoder fork."""
    src = Path(path).read_text()

    name_m = _RE_NAME.search(src)
    if name_m is None:
        raise ValueError(f"no family name in {path}")

    def field(key: str) -> int:
        m = re.search(rf"{key} = (\d+)", src)
        if m is None:
            raise ValueError(f"no {key} in {path}")
        return int(m.group(1))

    nbits = field("nbits")
    ncodes = field("ncodes")

    codes = [int(h, 16) for h in _RE_CODE_INDEXED.findall(src)]
    if not codes:
        block = _RE_CODE_BLOCK.search(src)
        if block is None:
            raise ValueError(f"no codes in {path}")
        codes = [int(h, 16) for h in _RE_HEX.findall(block.group(1))]
    if len(codes) != ncodes:
        raise ValueError(f"{name_m.group(1)}: {len(codes)} codes, expected {ncodes}")

    bit_x = [0] * nbits
    bit_y = [0] * nbits
    for idx, val in _RE_BIT_X.findall(src):
        bit_x[int(idx)] = int(val)
    for idx, val in _RE_BIT_Y.findall(src):
        bit_y[int(idx)] = int(val)

    reversed_m = _RE_REVERSED.search(src)
    if reversed_m is None:
        raise ValueError(f"no reversed_border in {path}")

    # A non-square family carries a second pair of dimensions.  TagFamily
    # models a square cell grid, so parsing one as square would render a
    # wrong tag silently -- refuse it instead.
    if "width_at_border_y" in src:
        raise ValueError(f"non-square families are not supported: {name_m.group(1)}")

    return TagFamily(
        name=name_m.group(1),
        nbits=nbits,
        ncodes=ncodes,
        width_at_border=field("width_at_border"),
        total_width=field("total_width"),
        reversed_border=reversed_m.group(1) == "true",
        codes=tuple(codes),
        bit_x=tuple(bit_x),
        bit_y=tuple(bit_y),
    )


def family_to_json(fam: TagFamily) -> dict[str, Any]:
    """Serialise a family, codes as hex strings to keep the JSON readable."""
    return {
        "name": fam.name,
        "nbits": fam.nbits,
        "ncodes": fam.ncodes,
        "width_at_border": fam.width_at_border,
        "total_width": fam.total_width,
        "reversed_border": fam.reversed_border,
        "codes": [f"{c:x}" for c in fam.codes],
        "bit_x": list(fam.bit_x),
        "bit_y": list(fam.bit_y),
    }


def family_from_json(obj: dict[str, Any]) -> TagFamily:
    """Inverse of :func:`family_to_json`."""
    return TagFamily(
        name=obj["name"],
        nbits=obj["nbits"],
        ncodes=obj["ncodes"],
        width_at_border=obj["width_at_border"],
        total_width=obj["total_width"],
        reversed_border=obj["reversed_border"],
        codes=tuple(int(c, 16) for c in obj["codes"]),
        bit_x=tuple(obj["bit_x"]),
        bit_y=tuple(obj["bit_y"]),
    )


def family_json_dir() -> Path:
    """Directory holding the shipped codebooks."""
    return Path(__file__).resolve().parent / "data" / "tag_families"


def available_families() -> list[str]:
    """Names of every shipped family, sorted."""
    return sorted(p.stem for p in family_json_dir().glob("*.json"))


@lru_cache(maxsize=None)
def load_family(name: str) -> TagFamily:
    """Load a shipped family by name, e.g. ``"tag36ARTag"``."""
    path = family_json_dir() / f"{name}.json"
    if not path.is_file():
        raise ValueError(
            f"unknown tag family {name!r}; available: {available_families()}"
        )
    return family_from_json(json.loads(path.read_text()))


def import_family_source(path: str | Path, dest_dir: str | Path | None = None) -> Path:
    """Parse a family ``.c`` source and write its codebook as JSON."""
    fam = parse_family_source(path)
    out_dir = Path(dest_dir) if dest_dir is not None else family_json_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{fam.name}.json"
    out.write_text(json.dumps(family_to_json(fam), indent=1) + "\n")
    return out
