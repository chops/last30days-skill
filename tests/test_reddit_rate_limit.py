"""Tests for keyless Reddit rate-limit configuration."""

from lib import http


def test_reddit_keyless_rate_limit_defaults_are_conservative(monkeypatch):
    monkeypatch.delenv("LAST30DAYS_REDDIT_KEYLESS_RATE_PER_SEC", raising=False)
    monkeypatch.delenv("LAST30DAYS_REDDIT_KEYLESS_BURST", raising=False)

    assert http._reddit_keyless_limiter_config() == (1.0, 1)


def test_reddit_keyless_rate_limit_env_is_clamped(monkeypatch):
    monkeypatch.setenv("LAST30DAYS_REDDIT_KEYLESS_RATE_PER_SEC", "20")
    monkeypatch.setenv("LAST30DAYS_REDDIT_KEYLESS_BURST", "99")

    assert http._reddit_keyless_limiter_config() == (5.0, 5)


def test_reddit_json_fetch_uses_shared_keyless_limiter(monkeypatch):
    acquired = []

    class FakeLimiter:
        def acquire(self):
            acquired.append(True)

    monkeypatch.setattr(http, "REDDIT_KEYLESS_LIMITER", FakeLimiter())
    monkeypatch.setattr(http, "get", lambda *args, **kwargs: {"ok": True})

    assert http.get_reddit_json("/r/test/comments/abc/title") == {"ok": True}
    assert acquired == [True]
