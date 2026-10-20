"""Tests for hh:mm:ss durations."""

from __future__ import annotations

import pytest

from yoto.live.duration import format_hms, parse_hms


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("00:00:01", 1),
        ("00:01:00", 60),
        ("01:00:00", 3600),
        ("01:30:00", 5400),
        ("90:00", 5400),
        ("1:2:3", 3723),
        ("  02:00:00  ", 7200),
        ("48:00:00", 172800),
    ],
)
def test_durations_an_operator_would_type(text, seconds):
    assert parse_hms(text) == seconds


@pytest.mark.parametrize(
    "text",
    [
        "",
        "abc",
        "1:99:00",  # 99 minutes is a typo, not 1h39m
        "00:00:99",
        "-01:00:00",
        "1",
        "1:2:3:4",
        "00:00:00",  # would record nothing
        "1.5:00:00",
        "01;00;00",
    ],
)
def test_things_that_are_not_durations_are_refused(text):
    with pytest.raises(ValueError):
        parse_hms(text)


def test_the_message_names_the_accepted_forms():
    # Read by somebody who has just mistyped into a browser field.
    with pytest.raises(ValueError, match="hh:mm:ss"):
        parse_hms("two hours")


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "00:00:00"), (61, "00:01:01"), (3661, "01:01:01"), (187804, "52:10:04")],
)
def test_formatting_does_not_wrap_at_a_day(seconds, text):
    assert format_hms(seconds) == text


def test_a_duration_survives_the_round_trip():
    for text in ("00:00:30", "01:30:00", "52:10:04"):
        assert format_hms(parse_hms(text)) == text
