"""Slack sender for live alerts: token file, background worker, retries.

The token is a secret: it is never logged, stored in ``status()``, put in a
problem string or an exception message.  Errors from ``post`` are reduced to
their class name before they are kept.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from yoto.constants import (
    LIVE_ALERT_DRAIN_S,
    LIVE_ALERT_SLACK_GIVE_UP_S,
    LIVE_ALERT_SLACK_MIN_INTERVAL_S,
)

logger = logging.getLogger(__name__)

_SLACK_URL = "https://slack.com/api/"
_HTTP_TIMEOUT_S = 10.0
_BACKOFF_CAP_S = 30.0
#: The token itself is refused: nothing can be sent until it is fixed.
_TOKEN_ERRORS = {
    "invalid_auth": "token rejected (invalid_auth)",
    "not_authed": "no token sent (not_authed)",
    "token_revoked": "token revoked (token_revoked)",
    "token_expired": "token expired (token_expired)",
    "account_inactive": "Slack app or user deactivated (account_inactive)",
    "missing_scope": "token lacks chat:write (missing_scope)",
}
#: This one message cannot be delivered; retrying will not help, but the
#: next one may well go through (the bot gets invited, the channel fixed).
_MESSAGE_ERRORS = {
    "channel_not_found": "channel not found (channel_not_found)",
    "not_in_channel": "bot not in channel: /invite it (not_in_channel)",
    "is_archived": "channel is archived (is_archived)",
    "invalid_arguments": "Slack refused the message (invalid_arguments)",
    "msg_too_long": "message too long (msg_too_long)",
    "no_text": "empty message (no_text)",
    "restricted_action": "posting not allowed in channel (restricted_action)",
}


def read_token(path: str) -> tuple[str | None, str | None]:
    """Return ``(token, problem)``; the problem text never holds the token."""
    path = os.path.expanduser(path)
    try:
        with open(path, encoding="utf-8") as fh:
            token = fh.read().strip()
        mode = os.stat(path).st_mode
    except OSError as exc:
        return None, f"cannot read token file ({type(exc).__name__})"
    if not token:
        return None, "token file is empty"
    if not token.startswith(("xoxb-", "xoxp-")):
        return None, "token file does not hold an xoxb-/xoxp- token"
    if mode & 0o077:
        return token, "token file readable by other users (chmod 600)"
    return token, None


def _http_post(method: str, payload: dict, token: str) -> dict:
    req = urllib.request.Request(
        _SLACK_URL + method,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            try:
                retry = int(exc.headers.get("Retry-After", 1))
            except (TypeError, ValueError):
                retry = 1
            return {"ok": False, "error": "ratelimited", "retry_after": retry}
        raise


class SlackSender:
    """Non-blocking Slack poster running on a daemon worker thread."""

    def __init__(
        self,
        token_path: str,
        *,
        post: Callable[[str, dict, str], dict] | None = None,
        min_interval_s: float = LIVE_ALERT_SLACK_MIN_INTERVAL_S,
        give_up_s: float = LIVE_ALERT_SLACK_GIVE_UP_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = token_path
        self._post = post or _http_post
        self._min_interval = min_interval_s
        self._give_up = give_up_s
        self._sleep = sleep
        self._clock = clock
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closing = False
        self._token: str | None = None
        self._last_post: float | None = None
        self._state = "off"
        self._problem: str | None = None
        self._warning: str | None = None
        self._sent = 0
        self._failed = 0
        self._last_error: str | None = None

    def __repr__(self) -> str:
        return f"SlackSender(state={self._state!r})"

    # -- public ------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="slack-sender", daemon=True
        )
        self._thread.start()
        self._load()

    def send(self, channel: str, text: str) -> bool:
        if self._thread is None or self._closing or self._state in ("off", "problem"):
            return False
        self._q.put_nowait(("send", channel, text, self._clock()))
        return True

    def reload_token(self) -> None:
        if self._thread is not None and not self._closing:
            self._q.put_nowait(("reload",))

    def status(self) -> dict:
        with self._lock:
            problem = self._problem
            if problem is None and self._state == "ok":
                problem = self._warning
            return {
                "state": self._state,
                "problem": problem,
                "sent": self._sent,
                "failed": self._failed,
                "last_error": self._last_error,
                "pending": self._q.qsize(),
            }

    def close(self, timeout: float = LIVE_ALERT_DRAIN_S) -> None:
        thread = self._thread
        if thread is None:
            return
        # Set first: queued messages still get one attempt each, but no
        # retry loop may outlast the drain.
        self._closing = True
        self._q.put(("stop",))
        thread.join(timeout)

    # -- worker ------------------------------------------------------------

    def _set(self, **kw: Any) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self, "_" + k, v)

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item[0] == "stop":
                    return
                if item[0] == "reload":
                    self._reload()
                elif item[0] == "auth":
                    self._auth()
                elif self._state == "problem":
                    self._set(failed=self._failed + 1)
                else:
                    self._deliver(item[1], item[2], item[3])
            except Exception as exc:  # the worker must never die
                self._set(last_error=type(exc).__name__)
                logger.debug("slack worker error: %s", type(exc).__name__)

    def _load(self) -> None:
        """Read the token file; queue the auth check when there is a token."""
        token, problem = read_token(self._path)
        self._token = token
        if token is None:
            self._set(state="problem", problem=problem, warning=None)
        else:
            self._set(state="checking", problem=None, warning=problem)
            self._q.put(("auth",))

    def _reload(self) -> None:
        self._load()

    def _auth(self) -> None:
        if self._token is None:
            return
        reply = self._call("auth.test", {}, self._clock())
        if reply is not None and reply.get("ok"):
            self._set(state="ok", problem=None)
        elif self._state != "problem":
            # Not a token error (those set "problem" in _call): most likely
            # no network.  Keep sending — each message retries on its own.
            self._set(
                state="unverified",
                problem="could not reach Slack to check the token (network?)",
            )

    def _deliver(self, channel: str, text: str, queued_at: float) -> None:
        reply = self._call(
            "chat.postMessage", {"channel": channel, "text": text}, queued_at
        )
        if reply is not None and reply.get("ok"):
            self._set(sent=self._sent + 1)
            if self._state == "unverified":
                self._set(state="ok", problem=None)
        else:
            self._set(failed=self._failed + 1)

    def _call(self, method: str, payload: dict, started: float) -> dict | None:
        """Post with pacing and retries; None when given up, else the reply."""
        backoff = 1.0
        while True:
            if self._last_post is not None and method == "chat.postMessage":
                wait = self._min_interval - (self._clock() - self._last_post)
                if wait > 0:
                    self._sleep(wait)
            if method == "chat.postMessage":
                self._last_post = self._clock()
            wait_s = backoff
            try:
                reply = self._post(method, payload, self._token or "")
            except Exception as exc:
                self._set(last_error=type(exc).__name__)
                reply = None
            if reply is not None:
                if reply.get("ok"):
                    return reply
                err = str(reply.get("error", "unknown"))
                if err in _TOKEN_ERRORS:
                    self._set(
                        state="problem", problem=_TOKEN_ERRORS[err], last_error=err
                    )
                    return reply
                if err in _MESSAGE_ERRORS:
                    self._set(last_error=_MESSAGE_ERRORS[err])
                    return reply
                self._set(last_error=err)
                if err == "ratelimited":
                    wait_s = max(float(reply.get("retry_after", 1) or 1), 1.0)
            if self._closing or self._clock() + wait_s - started > self._give_up:
                return reply or None
            self._sleep(wait_s)
            backoff = min(backoff * 2, _BACKOFF_CAP_S)
