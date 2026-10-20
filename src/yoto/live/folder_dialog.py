"""Open the desktop's own folder-chooser, on the machine running yoto.

A browser cannot hand back a filesystem path — an upload picker gives a
page file *contents*, and ``showDirectoryPicker`` gives a handle with a
bare name — and the path has to mean something to the process writing
the pickle.  So when the server has a desktop, it asks that desktop for
a folder and the page fills in what came back.  With no desktop (a
headless tracking box, an SSH session) the page falls back to listing
folders itself.

The dialog runs in a subprocess: a GUI toolkit wants the main thread,
which belongs to uvicorn.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading

logger = logging.getLogger(__name__)

#: How long a dialog may stay open before the request gives up on it.
#: Generous — somebody is reading their own directory tree — but bounded,
#: so a dialog left open behind another window cannot hold a worker
#: thread for the life of the process.
DIALOG_TIMEOUT: float = 300.0

#: One dialog at a time.  Without this, an impatient double-click stacks
#: windows on the operator's desktop, each holding its own request.
_lock = threading.Lock()


def dialog_available() -> bool:
    """Whether this machine can show a folder dialog at all."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if shutil.which("zenity"):
        return True
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    return True


def _zenity(initial: str | None) -> subprocess.CompletedProcess[str]:
    argv = [
        "zenity",
        "--file-selection",
        "--directory",
        "--title=Folder for yoto tracking data",
    ]
    if initial:
        argv.append(f"--filename={initial.rstrip('/')}/")
    return subprocess.run(argv, capture_output=True, text=True, timeout=DIALOG_TIMEOUT)


def _tk(initial: str | None) -> subprocess.CompletedProcess[str]:
    # Run tkinter in its own interpreter: it insists on the main thread,
    # and this is called from a request worker.
    script = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk(); root.withdraw()\n"
        "path = filedialog.askdirectory("
        "title='Folder for yoto tracking data', initialdir=%r)\n"
        "print(path or '')\n"
    ) % (initial or os.path.expanduser("~"))
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=DIALOG_TIMEOUT,
    )


def choose_folder(initial: str | None = None) -> str | None:
    """Ask the desktop for a folder.  ``None`` means the user cancelled.

    Raises :class:`RuntimeError` when no dialog could be shown, so the
    caller can fall back to letting the page list folders instead.
    """
    if not dialog_available():
        raise RuntimeError("This machine has no desktop to show a folder dialog on.")
    if not _lock.acquire(blocking=False):
        raise RuntimeError("A folder dialog is already open on the yoto machine.")
    try:
        runner = _zenity if shutil.which("zenity") else _tk
        try:
            done = runner(initial)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "The folder dialog was left open too long; nothing was chosen."
            ) from exc
        except OSError as exc:  # the tool vanished between check and run
            raise RuntimeError(f"Could not open a folder dialog: {exc}") from exc
        chosen = done.stdout.strip()
        if not chosen:
            # Cancelled.  Both tools report that as an empty selection;
            # zenity also exits non-zero, which is not an error here.
            return None
        if not os.path.isdir(chosen):
            raise RuntimeError(
                f"The dialog returned something that is not a folder: {chosen}"
            )
        return chosen
    finally:
        _lock.release()
