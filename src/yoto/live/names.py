"""Show a name instead of a tag number in the live view.

For showing the tracker to people who do not care that ant 99 is ant 99.
Display only: the pickle, the change log and every provenance field keep
the numeric tag IDs, so nothing downstream has to know a name existed.
"""

from __future__ import annotations

import logging

from yoto.exceptions import LiveSessionError

logger = logging.getLogger(__name__)


def load_names(path: str) -> dict[int, str]:
    """Read a ``<tag id> <name>`` file into a mapping.

    One entry per line, the ID first and the rest of the line the name,
    so a name may contain spaces::

        99 Lucie
        105 Alek
        # a comment, and blank lines, are skipped

    Raises :class:`~yoto.exceptions.LiveSessionError` naming the offending
    line when something will not parse — a typo that silently dropped a
    name would show a bare number on a screen people are watching, with
    nothing to say why.
    """
    names: dict[int, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError as exc:
        raise LiveSessionError(f"Cannot read the name file {path!r}: {exc}") from exc

    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise LiveSessionError(
                f"{path}:{number}: expected '<tag id> <name>', got {line!r}"
            )
        try:
            tag_id = int(parts[0])
        except ValueError:
            raise LiveSessionError(
                f"{path}:{number}: {parts[0]!r} is not a tag ID"
            ) from None
        name = parts[1].strip()
        if tag_id in names and names[tag_id] != name:
            # Last wins, but say so: two names for one tag is a mistake
            # somebody wants to hear about before the demo, not after.
            logger.warning(
                "%s:%d: tag %d was already named %r; using %r",
                path,
                number,
                tag_id,
                names[tag_id],
                name,
            )
        names[tag_id] = name

    if not names:
        raise LiveSessionError(
            f"No names in {path!r}; expected '<tag id> <name>' lines"
        )
    return names
