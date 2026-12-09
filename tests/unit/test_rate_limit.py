"""Tests for model-independent API rate-limit helpers."""

import pytest

from mnemos.api.rate_limit import parse_rate_limit, rate_limit_identity


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10/second", (10, 1)),
        ("100/minute", (100, 60)),
        ("250/hours", (250, 3600)),
        ("5000/day", (5000, 86400)),
    ],
)
def test_parse_rate_limit(value: str, expected: tuple[int, int]) -> None:
    assert parse_rate_limit(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "0/minute", "100", "100/week", "unlimited", "-1/second"],
)
def test_parse_rate_limit_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError):
        parse_rate_limit(value)


def test_rate_limit_identity_is_stable_and_does_not_expose_secret() -> None:
    identity = rate_limit_identity("secret-api-key", "127.0.0.1")

    assert identity == rate_limit_identity("secret-api-key", "10.0.0.1")
    assert "secret-api-key" not in identity
    assert len(identity) == 32


def test_rate_limit_identity_falls_back_to_client_ip() -> None:
    first = rate_limit_identity(None, "127.0.0.1")
    second = rate_limit_identity(None, "127.0.0.2")

    assert first != second
    assert "127.0.0.1" not in first
