"""Save every live parameter to a JSON file, and read one back.

The file is ``{"version": 1, "saved_utc": ..., "params": {...}}``.  Keeping
the values under ``"params"`` is the shape ``yoto.apriltag_presets``
already reads for an Optuna dump, and reading accepts a plain preset file
(a flat dict) too, so one Load button takes either.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from yoto.constants import LIVE_PARAMS_FILE_VERSION

if TYPE_CHECKING:  # pragma: no cover
    from yoto.live.params import LiveParams


def save_params_file(params: "LiveParams", path: str) -> str:
    """Write every parameter of *params* to *path*; return the full path."""
    path = os.path.abspath(os.path.expanduser(path))
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    data = {
        "version": LIVE_PARAMS_FILE_VERSION,
        "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": params.values(),
    }
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    return path


def read_params_file(path: str) -> dict[str, Any]:
    """The parameter values in *path*: a saved parameter file or a preset.

    Raises ``ValueError`` for a file that is not a JSON object or comes
    from a newer file version.
    """
    path = os.path.expanduser(path)
    with open(path) as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a parameter object")
    version = data.get("version")
    if isinstance(version, int) and version > LIVE_PARAMS_FILE_VERSION:
        raise ValueError(
            f"{path} was saved by a newer yoto (file version {version}); "
            "update yoto to load it"
        )
    if isinstance(data.get("params"), dict):
        values = data["params"]
    else:  # a flat preset file
        values = {k: v for k, v in data.items() if k not in ("version", "saved_utc")}
    return {k: v for k, v in values.items() if not k.startswith("_")}
