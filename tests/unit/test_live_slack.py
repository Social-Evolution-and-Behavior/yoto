"""Slack sender: token file, worker, retries.  Fake post, no network."""

from __future__ import annotations

import logging
import threading
import time

import pytest

from yoto.live.slack import SlackSender, read_token

TOKEN = "xoxb-1234-SECRETSECRET"


def _file(tmp_path, text, mode=0o600):
    p = tmp_path / "slack.txt"
    p.write_text(text)
    p.chmod(mode)
    return str(p)


def _wait(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


class Fake:
    """Recording post; replies come from a script, default ok."""

    def __init__(self, replies=None):
        self.calls = []
        self.replies = list(replies or [])

    def __call__(self, method, payload, token):
        self.calls.append((method, dict(payload), token))
        return self.replies.pop(0) if self.replies else {"ok": True}


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s

    def now(self):
        return self.t


def _sender(path, post, clk=None, **kw):
    clk = clk or Clock()
    return SlackSender(path, post=post, sleep=clk.sleep, clock=clk.now, **kw), clk


def test_read_token_reports_problems_without_the_token(tmp_path):
    tok, prob = read_token(str(tmp_path / "nope"))
    assert tok is None and prob
    tok, prob = read_token(_file(tmp_path, "  \n"))
    assert tok is None and prob
    tok, prob = read_token(_file(tmp_path, "abc-SECRETVALUE"))
    assert tok is None and prob and "SECRETVALUE" not in prob
    tok, prob = read_token(_file(tmp_path, TOKEN + "\n", 0o644))
    assert tok == TOKEN and "chmod 600" in prob and TOKEN not in prob
    assert read_token(_file(tmp_path, TOKEN)) == (TOKEN, None)


def test_missing_token_file_reports_and_never_raises(tmp_path):
    s, _ = _sender(str(tmp_path / "nope"), Fake())
    s.start()
    assert s.status()["state"] == "problem"
    assert s.send("#c", "hi") is False
    s.close(0.1)


def test_send_before_start_is_false(tmp_path):
    s, _ = _sender(_file(tmp_path, TOKEN), Fake())
    assert s.send("#c", "hi") is False
    assert s.status()["state"] == "off"


def test_auth_ok_then_post(tmp_path):
    f = Fake()
    s, _ = _sender(_file(tmp_path, TOKEN), f)
    s.start()
    assert s.send("#c", "hello") is True
    assert _wait(lambda: s.status()["sent"] == 1)
    assert [c[0] for c in f.calls] == ["auth.test", "chat.postMessage"]
    assert f.calls[1][1] == {"channel": "#c", "text": "hello"}
    assert f.calls[1][2] == TOKEN
    st = s.status()
    assert st["state"] == "ok" and st["failed"] == 0 and st["pending"] == 0
    s.close(0.5)


def test_ratelimited_is_retried_after_retry_after(tmp_path):
    f = Fake([{"ok": True}, {"ok": False, "error": "ratelimited", "retry_after": 7}])
    s, clk = _sender(_file(tmp_path, TOKEN), f)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["sent"] == 1)
    assert [c[0] for c in f.calls].count("chat.postMessage") == 2
    assert max(clk.sleeps) >= 7
    s.close(0.5)


def test_network_error_backs_off_then_gives_up(tmp_path):
    def boom(method, payload, token):
        if method == "auth.test":
            return {"ok": True}
        raise OSError("net down " + token)

    s, clk = _sender(_file(tmp_path, TOKEN), boom, give_up_s=10.0)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["failed"] == 1)
    assert 1 in clk.sleeps and 2 in clk.sleeps and 4 in clk.sleeps
    assert TOKEN not in str(s.status())
    s.close(0.5)


def test_channel_error_fails_that_message_only(tmp_path):
    # Forgetting /invite must not silence the alert for the rest of the
    # process: invite the bot, and the next message goes through.
    f = Fake(
        [
            {"ok": True},
            {"ok": False, "error": "not_in_channel"},
            {"ok": True},
        ]
    )
    s, _ = _sender(_file(tmp_path, TOKEN), f)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["failed"] == 1)
    st = s.status()
    assert st["state"] == "ok"
    assert "invite" in (st["last_error"] or "")
    assert s.send("#c", "y") is True
    assert _wait(lambda: s.status()["sent"] == 1)
    s.close(0.5)


@pytest.mark.parametrize("err", ["is_archived", "invalid_arguments", "msg_too_long"])
def test_other_message_errors_are_not_retried(tmp_path, err):
    f = Fake([{"ok": True}, {"ok": False, "error": err}])
    s, clk = _sender(_file(tmp_path, TOKEN), f)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["failed"] == 1)
    assert len([c for c in f.calls if c[0] == "chat.postMessage"]) == 1
    s.close(0.5)


@pytest.mark.parametrize("err", ["invalid_auth", "token_revoked", "missing_scope"])
def test_token_errors_on_a_message_set_problem(tmp_path, err):
    f = Fake([{"ok": True}, {"ok": False, "error": err}])
    s, _ = _sender(_file(tmp_path, TOKEN), f)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["state"] == "problem")
    assert err in s.status()["problem"]
    assert s.send("#c", "y") is False
    s.close(0.5)


def test_no_network_at_start_keeps_the_sender_usable(tmp_path):
    # auth.test giving up on a network error is not a bad token: once the
    # network is back, messages must go out without a restart.
    calls = {"n": 0}

    def flaky(method, payload, token):
        calls["n"] += 1
        if method == "auth.test":
            raise OSError("no route")
        return {"ok": True}

    s, _ = _sender(_file(tmp_path, TOKEN), flaky, give_up_s=3.0)
    s.start()
    assert _wait(lambda: s.status()["state"] == "unverified")
    assert s.status()["problem"]
    assert s.send("#c", "x") is True
    assert _wait(lambda: s.status()["sent"] == 1)
    s.close(0.5)


def test_bad_auth_sets_problem(tmp_path):
    s, _ = _sender(
        _file(tmp_path, TOKEN), Fake([{"ok": False, "error": "invalid_auth"}])
    )
    s.start()
    assert _wait(lambda: s.status()["state"] == "problem")
    assert "invalid_auth" in s.status()["problem"]
    s.close(0.5)


def test_min_interval_between_posts(tmp_path):
    s, clk = _sender(_file(tmp_path, TOKEN), Fake(), min_interval_s=1.0)
    s.start()
    s.send("#c", "a")
    s.send("#c", "b")
    assert _wait(lambda: s.status()["sent"] == 2)
    assert sum(clk.sleeps) >= 1.0 - 1e-9
    s.close(0.5)


def test_reload_token_recovers(tmp_path):
    path = str(tmp_path / "slack.txt")
    s, _ = _sender(path, Fake())
    s.start()
    assert s.status()["state"] == "problem"
    _file(tmp_path, TOKEN)
    s.reload_token()
    assert _wait(lambda: s.status()["state"] == "ok")
    s.close(0.5)


def test_close_drains_at_most_timeout(tmp_path):
    release = threading.Event()

    def stuck(method, payload, token):
        if method == "auth.test":
            return {"ok": True}
        release.wait(10)
        return {"ok": True}

    s = SlackSender(_file(tmp_path, TOKEN), post=stuck)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["pending"] == 0 or True)
    t0 = time.monotonic()
    s.close(timeout=0.2)
    assert time.monotonic() - t0 < 1.0
    release.set()


def test_token_never_logged(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    out = []

    def post(method, payload, token):
        if method == "auth.test":
            return {"ok": True}
        raise RuntimeError("fail " + token)

    s, _ = _sender(_file(tmp_path, TOKEN, 0o644), post, give_up_s=3.0)
    s.start()
    s.send("#c", "x")
    assert _wait(lambda: s.status()["failed"] == 1)
    out.append(repr(s))
    out.append(str(s.status()))
    s.close(0.5)
    bad, _ = _sender(_file(tmp_path, "nope-" + TOKEN), post)
    bad.start()
    bad.close(0.1)
    assert TOKEN not in caplog.text and TOKEN not in "".join(out)


@pytest.mark.parametrize("n", [0])
def test_close_without_start_is_safe(tmp_path, n):
    s, _ = _sender(_file(tmp_path, TOKEN), Fake())
    s.close(0.1)
