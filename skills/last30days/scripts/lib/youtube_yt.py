"""YouTube search and transcript extraction via yt-dlp for the v3.0.0 pipeline.

Uses yt-dlp (https://github.com/yt-dlp/yt-dlp) for both YouTube search and
transcript extraction. No API keys needed — just have yt-dlp installed.

Inspired by Peter Steinberger's toolchain approach (yt-dlp + summarize CLI).
"""

import copy
import json
import math
import os
import re
import shlex
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date as _date
from datetime import datetime as _datetime
from datetime import timedelta as _timedelta
from datetime import timezone as _timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Depth configurations: how many videos to search / transcribe
DEPTH_CONFIG = {
    "quick": 6,
    "default": 8,
    "deep": 40,
}

TRANSCRIPT_LIMITS = {
    "quick": 0,
    "default": 2,
    "deep": 8,
}

# Cumulative yt-dlp transcript-fetch stats for the current process. The final
# report only sees post-pruning items, so it can't distinguish "fetches failed
# (stale binary)" from "fetches succeeded but the videos were pruned later".
# quality_nudge reads these via last30days.py to suppress the stale-yt-dlp
# nudge when every attempted fetch actually succeeded. yt-dlp path only: the
# nudge diagnoses the local binary, not the ScrapeCreators API.
_TRANSCRIPT_FETCH_STATS = {"attempts": 0, "failures": 0, "rate_limited": 0}


def get_transcript_fetch_stats() -> Dict[str, int]:
    """Return cumulative transcript-fetch stats for this process."""
    return dict(_TRANSCRIPT_FETCH_STATS)


def reset_transcript_fetch_stats() -> None:
    """Reset cumulative transcript-fetch stats (used by tests)."""
    _TRANSCRIPT_FETCH_STATS["attempts"] = 0
    _TRANSCRIPT_FETCH_STATS["failures"] = 0
    _TRANSCRIPT_FETCH_STATS["rate_limited"] = 0

# Max words to keep from each transcript
TRANSCRIPT_MAX_WORDS = 5000

from . import dates, health, http, log, subproc
from .query import infer_query_intent

from .relevance import token_overlap_relevance as _compute_relevance

# yt-dlp transcript-fetch resilience. A non-zero yt-dlp exit means a real fetch
# error (rate-limit / bot-check / network), NOT "no captions" — yt-dlp exits 0
# with no file for a video that genuinely lacks the requested captions. So we
# capture the returncode, log a classified reason instead of failing silently,
# and retry transient errors a couple of times with a small per-video staggered
# backoff.
_TRANSCRIPT_MAX_RETRIES = 2
_TRANSCRIPT_BACKOFF_BASE = 2.0  # seconds; multiplied by (attempt + 1)
_TRANSCRIPT_TIMEOUT = 30  # seconds per yt-dlp attempt (keyless: no fallback to fail over to)
_TRANSCRIPT_FAST_TIMEOUT = 12  # seconds per attempt when a ScrapeCreators fallback exists
_SEARCH_TIMEOUT = 120  # seconds per ytsearch metadata extraction
# Comparison-mode fan-out (and nested transcript/comment pools) can stampede the
# same throttled YouTube IP. Cap concurrent yt-dlp processes process-wide.
_YTDLP_MAX_CONCURRENT = 2
_ytdlp_slots = threading.Semaphore(_YTDLP_MAX_CONCURRENT)
# In-run search cache: comparison mode re-issues identical ytsearch queries from
# every entity sub-run; cache hits avoid the redundant expensive --dump-json work.
# Inflight coalescing prevents N concurrent identical searches from all missing
# the cache and stampeding YouTube together.
_search_cache: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
_search_inflight: Dict[Tuple[str, int, str], tuple[threading.Event, list]] = {}
_search_cache_lock = threading.Lock()
# Comments are enrichment, not core evidence: keep the budget tight so a slow
# comment API can never dominate a run's wall clock (bounded to 3 videos).
_COMMENT_TIMEOUT = 20
_SC_LOW_CREDIT_THRESHOLD = 50  # warn once ScrapeCreators credits drop below this
_YOUTUBE_API_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_YOUTUBE_API_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
_YOUTUBE_API_DEFAULT_MAX_SEARCH_CALLS = 4
_YOUTUBE_API_SEARCH_DAILY_CALL_CAP = 100
_YOUTUBE_API_MAX_RESULTS = 50
_YOUTUBE_API_SEARCH_ORDERS = {"date", "rating", "relevance", "title", "videoCount", "viewCount"}
_YOUTUBE_API_VIDEO_DURATIONS = {"any", "long", "medium", "short"}
_YOUTUBE_API_LIMITER = http.RateLimiter(rate_per_sec=1.0, burst=1)
# Transient = worth retrying (and definitely not "no captions").
_TRANSIENT_RE = re.compile(
    r"429|too many requests|sign in to confirm|not a bot|rate.?limit"
    r"|temporarily|try again|timed out|timeout|connection|unable to (extract|download)"
    r"|failed to (extract|download)|got error|read error",
    re.IGNORECASE,
)
# A genuine no-captions signal — treat as no captions, never retry/surface.
_NO_CAPTION_RE = re.compile(
    r"no subtitles|requested (format|language)|there'?s no .*subtitles",
    re.IGNORECASE,
)


def extract_transcript_highlights(transcript: str, topic: str, limit: int = 5) -> list[str]:
    """Extract quotable highlights from a YouTube transcript.

    Filters filler (subscribe, welcome back, etc.), scores sentences by
    specificity (numbers, proper nouns, topic relevance), and returns
    the top highlights.
    """
    if not transcript:
        return []

    sentences = re.split(r'(?<=[.!?])\s+', transcript)

    # Fallback for punctuation-free transcripts (common with auto-captions):
    # chunk into ~20-word segments so they pass the 8-50 word filter.
    if len(sentences) <= 1 and len(transcript.split()) > 50:
        words = transcript.split()
        sentences = [' '.join(words[i:i+20]) for i in range(0, len(words), 20)]

    filler = [
        r"^(hey |hi |what's up|welcome back|in today's video|don't forget to)",
        r"(subscribe|like and comment|hit the bell|check out the link|down below)",
        r"^(so |and |but |okay |alright |um |uh )",
        r"(thanks for watching|see you (next|in the)|bye)",
    ]

    topic_words = [w.lower() for w in topic.lower().split() if len(w) > 2]

    candidates = []
    for sent in sentences:
        sent = sent.strip()
        words = sent.split()
        if len(words) < 8 or len(words) > 50:
            continue
        if any(re.search(p, sent, re.IGNORECASE) for p in filler):
            continue

        score = 0
        if re.search(r'\d', sent):
            score += 2
        if re.search(r'[A-Z][a-z]+', sent):
            score += 1
        if '?' in sent:
            score += 1
        sent_lower = sent.lower()
        if any(w in sent_lower for w in topic_words):
            score += 2

        candidates.append((score, sent))

    candidates.sort(key=lambda x: -x[0])
    return [sent for _, sent in candidates[:limit]]


def _log(msg: str):
    log.source_log("YouTube", msg, tty_only=False)


def reset_search_cache() -> None:
    """Clear the in-run ytsearch cache.

    Call at the start of each top-level research run so a long-lived process
    (agent host, REPL, test suite) does not reuse results across runs. Within
    one comparison fan-out the cache stays hot so identical queries coalesce.
    """
    with _search_cache_lock:
        _search_cache.clear()
        _search_inflight.clear()


def _env_positive_float(name: str, default: float) -> float:
    """Read a positive finite float from the environment, else ``default``."""
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else float(default)
    except ValueError:
        return float(default)
    if not math.isfinite(value) or value <= 0:
        return float(default)
    return value


def _search_timeout() -> float:
    """Return the ytsearch timeout, preserving the 120s default."""
    return _env_positive_float("LAST30DAYS_YT_SEARCH_TIMEOUT", float(_SEARCH_TIMEOUT))


def _run_ytdlp(cmd: List[str], *, timeout: float) -> subproc.SubprocResult:
    """Run a yt-dlp (or SSH-wrapped) command under the process-wide concurrency gate."""
    with _ytdlp_slots:
        return subproc.run_with_timeout(cmd, timeout=timeout)


def _claim_search_slot(
    cache_key: Tuple[str, int, str],
) -> tuple[Optional[Dict[str, Any]], Optional[threading.Event], Optional[list], bool]:
    """Return ``(cached, event, slot, is_leader)`` for search coalesce.

    - Cache hit: ``(payload, None, None, False)`` — caller returns ``payload``.
    - Waiter: ``(None, event, slot, False)`` — caller awaits ``slot`` via ``event``.
    - Leader: ``(None, event, slot, True)`` — caller runs yt-dlp and finishes the slot.
    """
    with _search_cache_lock:
        cached = _search_cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached), None, None, False
        existing = _search_inflight.get(cache_key)
        if existing is not None:
            return None, existing[0], existing[1], False
        event = threading.Event()
        slot: list = [None]
        _search_inflight[cache_key] = (event, slot)
        return None, event, slot, True


def _finish_search_slot(
    cache_key: Tuple[str, int, str],
    payload: Dict[str, Any],
    *,
    event: threading.Event,
    slot: list,
) -> Dict[str, Any]:
    """Publish a search result to waiters; cache only clean (non-error) payloads.

    Ownership is by slot identity: after ``reset_search_cache()`` clears the
    registry, a stale leader must still wake its own waiters but must not pop
    or overwrite a newer run's registration for the same key.
    """
    shared = copy.deepcopy(payload)
    with _search_cache_lock:
        if slot[0] is not None:
            # Idempotent re-finish of this slot (e.g. finally after return).
            event.set()
            return payload
        slot[0] = shared
        current = _search_inflight.get(cache_key)
        if current is not None and current[1] is slot:
            if not payload.get("error"):
                _search_cache[cache_key] = shared
            _search_inflight.pop(cache_key, None)
        # else: stale leader after a reset — wake local waiters only.
        event.set()
    return payload


def _await_search_slot(
    event: threading.Event,
    slot: list,
) -> Dict[str, Any]:
    """Wait for a leader search to publish.

    Waiters block until the leader finishes (success or failure). The leader
    path always publishes via ``_finish_search_slot``, including on unexpected
    exceptions, so a timed wait would only invent a false timeout while the
    leader was still queued behind other yt-dlp work.
    """
    event.wait()
    shared = slot[0]
    if isinstance(shared, dict):
        return copy.deepcopy(shared)
    return {"items": [], "error": "YouTube search failed"}


def classify_run_failure(detail: str) -> str:
    """Map yt-dlp's text-only throttling and bot-gate errors."""
    text = detail.lower()
    if any(marker in text for marker in ("yt-dlp not installed", "yt-dlp not found")):
        return health.SKIPPED_UNCONFIGURED
    if any(marker in text for marker in ("timed out", "timeout")):
        return health.TIMEOUT
    if any(
        marker in text
        for marker in ("http error 429", "confirm you're not a bot", "confirm you’re not a bot", "bot-gate")
    ):
        return health.RATE_LIMITED
    if any(marker in text for marker in ("sign in", "login required", "cookies are no longer valid")):
        return health.AUTH_FAILED
    return http.classify_failure(message=detail)


def is_ytdlp_installed() -> bool:
    """Check if yt-dlp is available locally, or if SSH routing is configured.

    When LAST30DAYS_YOUTUBE_SSH_HOST is set, returns True without a local check —
    yt-dlp lives on the remote host. Failures surface naturally on first use.
    """
    if _ytdlp_ssh_host():
        return True
    return shutil.which("yt-dlp") is not None


# Host aliases must be plain hostnames / SSH config aliases — no flags, no
# shell metacharacters. Rejects any value that could be reinterpreted by ssh
# (or the surrounding shell) as something other than a destination.
_SSH_HOST_ALIAS_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


def _ytdlp_ssh_host() -> Optional[str]:
    """Return SSH host alias if yt-dlp should be routed via SSH, else None.

    Set LAST30DAYS_YOUTUBE_SSH_HOST=<ssh-alias> (e.g. 'macmini') in the environment
    to route yt-dlp through SSH for residential IP egress. This bypasses
    YouTube's bot-wall on datacenter IPs (Hetzner, DigitalOcean, AWS, etc.)
    where ytsearch returns 0 results regardless of cookies.

    The remote host must have yt-dlp installed and reachable via the named
    SSH alias (configured in ~/.ssh/config). On macOS hosts with Homebrew,
    add brew shellenv to ~/.zshenv (not just ~/.zprofile) so non-login SSH
    shells find yt-dlp on PATH.

    Validation: host value must match ``[A-Za-z0-9._-]+``. Anything starting
    with ``-`` or containing shell/SSH metacharacters is rejected with a
    stderr warning and treated as unset, so a misconfigured or attacker-
    controlled value can't slip through as an SSH option flag or proxy command.
    The ``--`` option terminator in ``_wrap_ytdlp_cmd`` is a second line of
    defense; this regex closes the door on the env var ever reaching ssh
    in the first place.

    To use a value from ~/.config/last30days/.env, export it into the
    environment before invoking the engine, e.g. in a wrapper:
        set -a; source ~/.config/last30days/.env; set +a
        python3 last30days.py "..."
    """
    host = os.environ.get("LAST30DAYS_YOUTUBE_SSH_HOST", "").strip()
    if not host:
        return None
    if not _SSH_HOST_ALIAS_RE.match(host):
        sys.stderr.write(
            f"[youtube_yt] WARNING: LAST30DAYS_YOUTUBE_SSH_HOST={host!r} "
            "does not look like a plain hostname/alias; ignoring. "
            "Expected pattern: letters, digits, dot, underscore, hyphen.\n"
        )
        return None
    return host


def _wrap_ytdlp_cmd(cmd: List[str]) -> List[str]:
    """Wrap a yt-dlp command list with `ssh <host>` when SSH routing is set.

    Args are shell-quoted to survive the remote shell. Uses BatchMode=yes so
    a misconfigured key fails fast instead of hanging on a password prompt.
    The `--` option terminator prevents an SSH option-injection if
    LAST30DAYS_YOUTUBE_SSH_HOST were ever set to a value starting with `-`.
    """
    host = _ytdlp_ssh_host()
    if not host:
        return cmd
    remote_cmd = " ".join(shlex.quote(a) for a in cmd)
    return ["ssh", "-o", "BatchMode=yes", "--", host, remote_cmd]


def _extract_core_subject(topic: str) -> str:
    """Extract core subject from verbose query for YouTube search.

    NOTE: 'tips', 'tricks', 'tutorial', 'guide', 'review', 'reviews'
    are intentionally KEPT — they're YouTube content types that improve search.
    """
    from .query import VIRAL_NOISE, extract_core_subject
    # YouTube extends VIRAL_NOISE with temporal/meta words the planner emits
    # that don't appear in YouTube titles (months, recent year tokens, etc.).
    _YT_EXTRA = frozenset({
        'last', 'days', 'recent', 'recently', 'month', 'week',
        'january', 'february', 'march', 'april', 'may', 'june',
        'july', 'august', 'september', 'october', 'november', 'december',
        '2025', '2026', '2027',
        'music', 'public', 'appearances', 'developments', 'discussions', 'coverage',
    })
    return extract_core_subject(topic, noise=VIRAL_NOISE | _YT_EXTRA)


def expand_youtube_queries(topic: str, depth: str) -> List[str]:
    """Generate multiple YouTube search queries from a topic.

    Mirrors reddit.py's expand_reddit_queries() pattern:
    1. Extract core subject (strip noise words)
    2. Include original topic if different from core
    3. Add intent-specific OR-joined content-type variants
    4. Cap by depth: 1 for quick, 2 for default, 3 for deep

    Returns 1-3 query strings depending on depth.
    """
    core = _extract_core_subject(topic)
    queries = [core]

    # Include cleaned original topic as variant if different from core
    original_clean = topic.strip().rstrip('?!.')
    if core.lower() != original_clean.lower() and len(original_clean.split()) <= 8:
        queries.append(original_clean)

    qtype = infer_query_intent(topic)

    # Intent-specific YouTube content-type variants
    if qtype == "opinion":
        queries.append(f"{core} review OR reaction OR breakdown")
    elif qtype == "product":
        queries.append(f"{core} review OR comparison OR unboxing")
    elif qtype == "comparison":
        queries.append(f"{core} vs OR compared OR head to head")
    elif qtype == "how_to":
        queries.append(f"{core} tutorial OR guide OR explained")
    else:
        # breaking_news / general — YouTube content types
        queries.append(f"{core} review OR reaction OR breakdown")

    # Deep depth: add full-length content variant
    if depth == "deep":
        queries.append(f"{core} full OR complete OR official")

    # Cap by depth budget
    caps = {"quick": 1, "default": 2, "deep": 3}
    cap = caps.get(depth, 2)
    return queries[:cap]


def search_youtube(
    topic: str,
    from_date: str,
    to_date: str,
    depth: str = "default",
) -> Dict[str, Any]:
    """Search YouTube via yt-dlp. No API key needed.

    Args:
        topic: Search topic
        from_date: Start date (YYYY-MM-DD)
        to_date: End date (YYYY-MM-DD)
        depth: 'quick', 'default', or 'deep'

    Returns:
        Dict with 'items' list of video metadata dicts.
    """
    if not is_ytdlp_installed():
        return {"items": [], "error": "yt-dlp not installed"}

    count = DEPTH_CONFIG.get(depth, DEPTH_CONFIG["default"])
    core_topic = _extract_core_subject(topic)
    cache_key = (core_topic, count, from_date)
    timeout = _search_timeout()

    cached, event, slot, is_leader = _claim_search_slot(cache_key)
    if cached is not None:
        _log(f"YouTube search cache hit for '{core_topic}' (count={count})")
        return cached
    assert event is not None and slot is not None
    if not is_leader:
        _log(f"YouTube search awaiting in-flight query for '{core_topic}'")
        return _await_search_slot(event, slot)

    def _publish(payload: Dict[str, Any]) -> Dict[str, Any]:
        return _finish_search_slot(cache_key, payload, event=event, slot=slot)

    _log(f"Searching YouTube for '{core_topic}' (since {from_date}, count={count})")

    # yt-dlp search with full metadata (no --flat-playlist so dates are real).
    # NOTE: --dateafter intentionally omitted — YouTube search returns
    # relevance-sorted results and strict date filtering returns 0 for
    # evergreen topics. Python soft filter (below) handles date filtering.
    cmd = [
        "yt-dlp",
        "--ignore-config",
        "--no-cookies-from-browser",
        f"ytsearch{count}:{core_topic}",
        "--dump-json",
        "--no-warnings",
        "--no-download",
    ]
    cmd = _wrap_ytdlp_cmd(cmd)
    ssh_host = _ytdlp_ssh_host()

    published: Dict[str, Any] | None = None
    try:
        try:
            result = _run_ytdlp(cmd, timeout=timeout)
        except subproc.SubprocTimeout:
            _log(f"YouTube search timed out ({timeout:g}s)")
            published = _publish(
                {"items": [], "error": f"Search timed out after {timeout:g}s"}
            )
            return published
        except FileNotFoundError:
            published = _publish({"items": [], "error": "yt-dlp not found"})
            return published

        stdout = result.stdout
        if ssh_host and result.returncode != 0 and not stdout.strip():
            stderr_first = (result.stderr or "").strip().splitlines()
            first_line = stderr_first[0] if stderr_first else "(no stderr)"
            _log(
                f"YouTube search via SSH host {ssh_host!r} failed "
                f"(rc={result.returncode}): {first_line}"
            )
            published = _publish(
                {"items": [], "error": f"SSH routing to {ssh_host!r} failed: {first_line}"},
            )
            return published
        if not stdout.strip():
            _log("YouTube search returned 0 results")
            published = _publish({"items": []})
            return published

        # Parse JSON-per-line output
        items = []
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                video = json.loads(line)
            except json.JSONDecodeError:
                continue

            video_id = video.get("id", "")
            view_count = video.get("view_count") if video.get("view_count") is not None else 0
            like_count = video.get("like_count") if video.get("like_count") is not None else 0
            comment_count = video.get("comment_count") if video.get("comment_count") is not None else 0
            upload_date = video.get("upload_date", "")  # YYYYMMDD

            # Convert YYYYMMDD to YYYY-MM-DD
            date_str = None
            if upload_date and len(upload_date) == 8:
                date_str = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"

            description = str(video.get("description", ""))[:500]
            items.append({
                "video_id": video_id,
                "title": video.get("title", ""),
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "channel_name": video.get("channel", video.get("uploader", "")),
                "date": date_str,
                "engagement": {
                    "views": view_count,
                    "likes": like_count,
                    "comments": comment_count,
                },
                "duration": video.get("duration"),
                "relevance": _compute_relevance(core_topic, f"{video.get('title', '')} {description}"),
                "why_relevant": f"YouTube: {video.get('title', core_topic)[:60]}",
                "description": description,
            })

        # Soft date filter: prefer recent items but fall back to all if too few
        recent = [i for i in items if i["date"] and i["date"] >= from_date]
        if len(recent) >= 3:
            items = recent
            _log(f"Found {len(items)} videos within date range")
        else:
            _log(f"Found {len(items)} videos ({len(recent)} within date range, keeping all)")

        # Sort by views descending
        items.sort(key=lambda x: x["engagement"]["views"], reverse=True)
        published = _publish({"items": items})
        return published
    except Exception as exc:
        # Post-subprocess failures (parse/relevance/sort) must still unblock
        # coalesced waiters — otherwise the inflight key orphans forever.
        published = _publish({"items": [], "error": str(exc)})
        return published
    finally:
        if published is None:
            _publish({"items": [], "error": "YouTube search failed"})


def _clean_vtt(vtt_text: str) -> str:
    """Convert VTT subtitle format to clean plaintext."""
    # Strip VTT header
    text = re.sub(r'^WEBVTT.*?\n\n', '', vtt_text, flags=re.DOTALL)
    # Strip timestamps
    text = re.sub(r'\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}.*\n', '', text)
    # Strip position/alignment tags
    text = re.sub(r'<[^>]+>', '', text)
    # Strip cue numbers
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    # Deduplicate overlapping lines
    lines = text.strip().split('\n')
    seen = set()
    unique = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            unique.append(stripped)
    return re.sub(r'\s+', ' ', ' '.join(unique)).strip()


_YT_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _fetch_transcript_direct(
    video_id: str,
    timeout: int = 30,
    status: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Fetch YouTube transcript via direct HTTP without yt-dlp.

    Scrapes the watch page HTML for the captions track URL in
    ytInitialPlayerResponse, then fetches the VTT subtitle file.

    Args:
        video_id: YouTube video ID
        timeout: HTTP request timeout in seconds
        status: Optional dict mutated to record per-video signals. Sets
            ``status["no_caption_tracks"] = True`` when the player response
            confirms the uploader has no caption tracks (vs. fetch failure).

    Returns:
        Raw VTT text, or None if captions are unavailable.
    """
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    headers = {
        "User-Agent": _YT_USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
    }

    # Step 1: Fetch the watch page HTML
    req = urllib.request.Request(watch_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        _log(f"Direct transcript: failed to fetch watch page for {video_id}: {exc}")
        return None

    # Step 2: Extract captions URL from ytInitialPlayerResponse
    # YouTube embeds this as a JS variable in the page HTML
    match = re.search(
        r'ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;(?:\s*var\s|\s*<\/script>)',
        html,
    )
    if not match:
        # Fallback: try the JSON embedded in the script tag
        match = re.search(
            r'var\s+ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;',
            html,
        )
    if not match:
        _log(f"Direct transcript: no ytInitialPlayerResponse found for {video_id}")
        return None

    try:
        player_response = json.loads(match.group(1))
    except json.JSONDecodeError:
        _log(f"Direct transcript: failed to parse ytInitialPlayerResponse for {video_id}")
        return None

    # Navigate to caption tracks
    captions = player_response.get("captions", {})
    renderer = captions.get("playerCaptionsTracklistRenderer", {})
    caption_tracks = renderer.get("captionTracks", [])

    if not caption_tracks:
        _log(f"Direct transcript: no caption tracks for {video_id}")
        if status is not None:
            status["no_caption_tracks"] = True
        return None

    # Find English track (prefer exact 'en', then any en variant, then first track)
    base_url = None
    for track in caption_tracks:
        lang = track.get("languageCode", "")
        if lang == "en":
            base_url = track.get("baseUrl")
            break
    if not base_url:
        for track in caption_tracks:
            lang = track.get("languageCode", "")
            if lang.startswith("en"):
                base_url = track.get("baseUrl")
                break
    if not base_url:
        # Fall back to first available track
        base_url = caption_tracks[0].get("baseUrl")
    if not base_url:
        _log(f"Direct transcript: no baseUrl in caption tracks for {video_id}")
        return None

    # Step 3: Fetch the VTT subtitle file
    sep = "&" if "?" in base_url else "?"
    vtt_url = f"{base_url}{sep}fmt=vtt"
    vtt_req = urllib.request.Request(vtt_url, headers=headers)
    try:
        with urllib.request.urlopen(vtt_req, timeout=timeout) as resp:
            vtt_text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        _log(f"Direct transcript: failed to fetch VTT for {video_id}: {exc}")
        return None

    if not vtt_text or not vtt_text.strip():
        return None

    return vtt_text


def _fetch_transcript_ytdlp_via_ssh(video_id: str, ssh_host: str) -> Optional[str]:
    """Fetch transcript via yt-dlp on a remote SSH host (mktemp + cat pipeline)."""
    if not _SSH_HOST_ALIAS_RE.match(ssh_host):
        return None
    url = f"https://www.youtube.com/watch?v={video_id}"
    quoted_url = shlex.quote(url)
    sub_langs = shlex.quote(_ytdlp_sub_langs())
    remote_script = (
        "set -e; "
        "TMPD=$(mktemp -d); "
        "yt-dlp --ignore-config --no-cookies-from-browser "
        f"--write-auto-subs --sub-lang {sub_langs} --sub-format vtt "
        "--skip-download --no-warnings "
        f'-o "$TMPD/%(id)s" {quoted_url} >/dev/null 2>&1 || true; '
        'VTT=$(find "$TMPD" -maxdepth 1 -name "*.vtt" 2>/dev/null | head -1); '
        '[ -n "$VTT" ] && cat "$VTT"; '
        'rm -rf "$TMPD"'
    )
    cmd = ["ssh", "-o", "BatchMode=yes", "--", ssh_host, remote_script]
    try:
        result = _run_ytdlp(cmd, timeout=45)
    except subproc.SubprocTimeout:
        _log(f"SSH yt-dlp transcript timed out for {video_id} via {ssh_host!r}")
        return None
    except FileNotFoundError:
        _log("ssh executable not found; cannot route transcript fetch")
        return None
    out = result.stdout or ""
    if not out.strip().startswith("WEBVTT"):
        if result.returncode != 0 and result.stderr:
            first_line = result.stderr.strip().splitlines()[0]
            _log(
                f"SSH yt-dlp transcript via {ssh_host!r} failed for "
                f"{video_id} (rc={result.returncode}): {first_line}"
            )
        return None
    return out


def _ytdlp_sub_langs() -> str:
    """Caption languages to try, from LAST30DAYS_YT_SUB_LANGS (default en,es,pt)."""
    raw = os.environ.get("LAST30DAYS_YT_SUB_LANGS", "").strip()
    if not raw:
        return "en,es,pt"
    return ",".join(code.strip().lower() for code in raw.split(",") if code.strip()) or "en,es,pt"


def _transcript_fast_timeout() -> float:
    """Return the keyed-run yt-dlp timeout, preserving the 12s default."""
    return _env_positive_float(
        "LAST30DAYS_YT_TRANSCRIPT_FAST_TIMEOUT",
        float(_TRANSCRIPT_FAST_TIMEOUT),
    )

def _pick_ytdlp_vtt(video_id: str, temp_dir: str, priority: List[str]) -> Optional[Path]:
    """Return the best on-disk VTT match for video_id, preferring priority order."""
    matches = list(Path(temp_dir).glob(f"{video_id}*.vtt"))
    if not matches:
        return None
    priority_index = {code: i for i, code in enumerate(priority)}

    def rank(p: Path) -> int:
        stem = p.stem
        suffix = stem[len(video_id) + 1:] if stem.startswith(video_id + ".") else ""
        code = suffix.split("-")[0].split(".")[0]
        return priority_index.get(code, len(priority_index))

    return sorted(matches, key=rank)[0]


def _transcript_backoff(video_id: str, attempt: int) -> float:
    """Backoff seconds before a transcript retry.

    Staggered per-video (a sub-second offset derived from the id) so parallel
    workers don't retry in lockstep and re-trip YouTube's limiter.
    """
    offset = (sum(ord(c) for c in video_id) % 1000) / 1000.0  # 0.0–1.0s
    return _TRANSCRIPT_BACKOFF_BASE * (attempt + 1) + offset


def _read_vtt(video_id: str, temp_dir: str) -> Optional[str]:
    """Return the VTT text yt-dlp wrote for ``video_id``, or None if absent."""
    vtt_path = _pick_ytdlp_vtt(video_id, temp_dir, _ytdlp_sub_langs().split(","))
    if vtt_path is None:
        return None

    try:
        return vtt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _fetch_transcript_ytdlp(
    video_id: str,
    temp_dir: str,
    status: Optional[Dict[str, Any]] = None,
    fast_fail: bool = False,
) -> Optional[str]:
    """Fetch transcript using yt-dlp (original implementation).

    Args:
        video_id: YouTube video ID
        temp_dir: Temporary directory for subtitle files
        status: Optional dict mutated to record a yt-dlp failure reason
            (``status["ytdlp_error"]``) so the caller can tell a real fetch
            error (rate-limit / bot-check / network / timeout) apart from a
            video that genuinely has no captions, and skip the misleading
            "no captions found" log + the YouTube-blocked HTTP fallback.
        fast_fail: When True, a ScrapeCreators fallback is available, so a
            transient failure (429 / bot-gate) should fail over fast rather
            than retry into the same rate limit. Collapses to a single attempt
            with a shorter per-attempt timeout. The slow thing in a run is
            yt-dlp retrying, not the fast SC fetch, so this is what keeps
            "yt-dlp first" from reintroducing the multi-minute hang.

    Returns:
        Raw VTT text, or None if no captions are available or the fetch failed.
        On a hard (non-no-caption) failure, sets ``status["ytdlp_error"]``.
    """
    cmd = [
        "yt-dlp",
        "--ignore-config",
        "--no-cookies-from-browser",
        "--write-auto-subs",
        "--sub-lang", _ytdlp_sub_langs(),
        "--sub-format", "vtt",
        "--skip-download",
        "--no-warnings",
        "-o", f"{temp_dir}/%(id)s",
        f"https://www.youtube.com/watch?v={video_id}",
    ]

    timeout = _transcript_fast_timeout() if fast_fail else _TRANSCRIPT_TIMEOUT
    attempts = 1 if fast_fail else _TRANSCRIPT_MAX_RETRIES + 1
    last_reason: Optional[str] = None
    for attempt in range(attempts):
        try:
            result = _run_ytdlp(cmd, timeout=timeout)
        except subproc.SubprocTimeout:
            last_reason = f"timed out after {timeout}s"
            _log(f"yt-dlp transcript timed out after {timeout}s for {video_id} "
                 f"(attempt {attempt + 1}/{attempts})")
            # yt-dlp downloads requested languages sequentially. A timeout can
            # therefore leave a complete first-choice VTT on disk; keep it
            # instead of spending a ScrapeCreators fallback credit.
            partial_vtt = _read_vtt(video_id, temp_dir)
            if partial_vtt is not None:
                return partial_vtt
            if attempt < attempts - 1:
                time.sleep(_transcript_backoff(video_id, attempt))
                continue
            break
        except FileNotFoundError:
            # yt-dlp binary missing — not transient, not retryable.
            if status is not None:
                status["ytdlp_error"] = "yt-dlp not found"
            return None

        if result.returncode == 0:
            vtt = _read_vtt(video_id, temp_dir)
            if vtt is not None:
                return vtt
            # Exit 0 with no file == the uploader has no matching captions.
            # Genuine no-captions: return quietly (caller may still try direct).
            return None

        # Non-zero exit, but yt-dlp may have written a usable VTT before the
        # failing language errored. With the default `--sub-lang en,es,pt`, an
        # English video fetches `en` fine, then `es`/`pt` hit a 429 and yt-dlp
        # exits non-zero — yet the `en` track is already on disk. A partial
        # success is still a real transcript, so salvage any VTT before
        # classifying this as an error (and, worse, retrying straight back into
        # the same rate limit). This is the root cause of the 0/N transcript
        # runs reported when every video had captions.
        partial_vtt = _read_vtt(video_id, temp_dir)
        if partial_vtt is not None:
            return partial_vtt

        # Non-zero exit == a real error worth classifying & surfacing.
        stderr = (result.stderr or "").strip()
        snippet = (stderr.splitlines()[-1][:200] if stderr
                   else f"exit {result.returncode}")
        if _NO_CAPTION_RE.search(stderr):
            # yt-dlp can exit non-zero when the requested language is absent.
            # Treat as genuine no-captions, not an error worth retrying.
            return None
        last_reason = snippet
        if classify_run_failure(snippet) == health.RATE_LIMITED:
            _log(f"yt-dlp transcript rate-limited for {video_id}: {snippet}")
            break
        if _TRANSIENT_RE.search(stderr) and attempt < attempts - 1:
            _log(f"yt-dlp transcript transient failure for {video_id} "
                 f"(attempt {attempt + 1}/{attempts}): {snippet}")
            time.sleep(_transcript_backoff(video_id, attempt))
            continue
        # Non-transient, or retries exhausted — surface the real reason.
        _log(f"yt-dlp transcript failed for {video_id} "
             f"(exit {result.returncode}): {snippet}")
        break

    if status is not None and last_reason is not None:
        status["ytdlp_error"] = last_reason
    return None


def _should_try_sc_transcript(status: Optional[Dict[str, Any]]) -> bool:
    """Whether to spend a ScrapeCreators credit after the keyless cascade failed.

    Skip when the keyless path *proved* the uploader has no caption track
    (``no_caption_tracks``): SC would also return nothing, so a credit would be
    wasted. A transient hard failure (``ytdlp_error``: 429 / bot-gate / timeout)
    is a false negative, so SC is worth trying.
    """
    st = status or {}
    return not st.get("no_caption_tracks")


def fetch_transcript(
    video_id: str,
    temp_dir: str,
    status: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
) -> Optional[str]:
    """Fetch auto-generated transcript for a YouTube video.

    Uses yt-dlp when available (preferred, more robust). Falls back to
    direct HTTP transcript fetching when yt-dlp is not installed, and finally
    to the ScrapeCreators transcript endpoint when a key is present and the
    keyless cascade comes back empty.

    Args:
        video_id: YouTube video ID
        temp_dir: Temporary directory for subtitle files
        status: Optional dict mutated by the direct-HTTP path to record
            per-video signals like ``no_caption_tracks``. Used to surface a
            captions-disabled count so the quality nudge avoids false-positive
            "stale yt-dlp" flags.
        token: Optional ScrapeCreators API key. When present, yt-dlp fails over
            fast (see ``_fetch_transcript_ytdlp`` ``fast_fail``) and a true hard
            failure falls back to the SC transcript endpoint. A credit is only
            spent on a genuine yt-dlp failure, never on success and never on a
            video proven to have no captions. None preserves keyless behavior.

    Returns:
        Plaintext transcript string, or None if no captions available.
    """
    raw_vtt = None
    ssh_host = _ytdlp_ssh_host()
    if ssh_host and is_ytdlp_installed():
        raw_vtt = _fetch_transcript_ytdlp_via_ssh(video_id, ssh_host)
        if not raw_vtt:
            _log(f"SSH yt-dlp transcript failed for {video_id}, trying direct HTTP fallback")
            raw_vtt = _fetch_transcript_direct(video_id, status=status)
    elif is_ytdlp_installed():
        raw_vtt = _fetch_transcript_ytdlp(
            video_id, temp_dir, status=status, fast_fail=bool(token),
        )
        if not raw_vtt:
            ytdlp_error = (status or {}).get("ytdlp_error")
            if ytdlp_error:
                # Hard failure (429 / bot-gate / timeout). The direct-HTTP
                # fallback is also YouTube-blocked, so skip it and let the
                # ScrapeCreators fallback below handle it when a key is present.
                _log(f"Transcript fetch failed for {video_id}: {ytdlp_error}")
            else:
                _log(f"yt-dlp found no captions for {video_id}, trying direct HTTP fallback")
                raw_vtt = _fetch_transcript_direct(video_id, status=status)
    else:
        _log("yt-dlp not installed, using direct HTTP transcript fetch")
        raw_vtt = _fetch_transcript_direct(video_id, status=status)

    if raw_vtt:
        transcript = _clean_vtt(raw_vtt)
        # Truncate to max words
        words = transcript.split()
        if len(words) > TRANSCRIPT_MAX_WORDS:
            transcript = ' '.join(words[:TRANSCRIPT_MAX_WORDS]) + '...'
        return transcript if transcript else None

    # Keyless cascade produced nothing. When a ScrapeCreators key is present and
    # the video was not proven caption-less, fall back to the SC transcript
    # endpoint (fetched server-side: no 429, cookies, or PO tokens). Returns
    # already-cleaned, word-capped plaintext.
    if token and _should_try_sc_transcript(status):
        sc_transcript = _sc_fetch_transcript(video_id, token)
        if sc_transcript:
            # The keyless cascade (yt-dlp / direct HTTP) already logged its
            # failure above. Without this line that failure is the last thing
            # printed for this video, and the batch summary in
            # fetch_transcripts_parallel() counts it as a plain success —
            # making a rate-limited/bot-gated run look like nothing went
            # wrong. Log the rescue and flag it in `status` so the summary
            # can report it explicitly instead of masking it (#831).
            _log(f"ScrapeCreators transcript fallback rescued {video_id} "
                 f"after the keyless fetch cascade failed")
            if status is not None:
                status["sc_rescued"] = True
            return sc_transcript

    _log(f"No transcript available for {video_id}")
    return None


def fetch_transcripts_parallel(
    video_ids: List[str],
    max_workers: int = 5,
    out_captions_disabled: Optional[Set[str]] = None,
    token: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Fetch transcripts for multiple videos in parallel.

    Args:
        video_ids: List of YouTube video IDs
        max_workers: Max parallel fetches
        out_captions_disabled: Optional set mutated to record video_ids whose
            uploader confirmed no caption tracks (vs. transient fetch failures).
            Backward-compatible: callers that don't care can omit.
        token: Optional ScrapeCreators API key, threaded to each
            ``fetch_transcript`` so the per-video SC fallback activates on
            yt-dlp failure. None preserves keyless behavior.

    Returns:
        Dict mapping video_id to transcript text (or None).
    """
    if not video_ids:
        return {}

    _log(f"Fetching transcripts for {len(video_ids)} videos")

    results = {}
    statuses: Dict[str, Dict[str, Any]] = {vid: {} for vid in video_ids}
    with tempfile.TemporaryDirectory() as temp_dir:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                http.submit_with_context(
                    executor, fetch_transcript, vid, temp_dir, statuses[vid], token,
                ): vid
                for vid in video_ids
            }
            for future in as_completed(futures):
                vid = futures[future]
                try:
                    results[vid] = future.result()
                except OSError as exc:
                    _log(f"Transcript fetch error for {vid}: {exc}")
                    results[vid] = None
                except Exception as exc:
                    _log(f"Unexpected transcript error for {vid}: {type(exc).__name__}: {exc}")
                    results[vid] = None

    if out_captions_disabled is not None:
        for vid, st in statuses.items():
            if st.get("no_caption_tracks"):
                out_captions_disabled.add(vid)

    got = sum(1 for v in results.values() if v)
    errors = sum(1 for v in results.values() if v is None)
    # `got` includes videos that only succeeded because the ScrapeCreators
    # fallback rescued a failed keyless fetch — yt-dlp when available, or the
    # direct HTTP path alone (see fetch_transcript()). Folding
    # those into a bare "M failed" count previously made a fully rate-limited
    # yt-dlp run — every fetch failing, silently saved by the fallback — read
    # as "0 failed", with no trace of the fallback ever having fired (#831).
    # Surface the split so the summary can't misrepresent a masked failure
    # as a clean success.
    sc_rescued = sum(1 for st in statuses.values() if st.get("sc_rescued"))
    if sc_rescued:
        _log(f"Got transcripts for {got}/{len(video_ids)} videos "
             f"({errors} failed, {sc_rescued} rescued via ScrapeCreators fallback)")
    else:
        _log(f"Got transcripts for {got}/{len(video_ids)} videos ({errors} failed)")
    return results


def backfill_transcripts(
    items: List[Any], topic: str = "", depth: str = "default",
    token: Optional[str] = None,
) -> None:
    """Second-pass transcript fetch for finalized items that lack one (#542).

    ``token`` is the optional ScrapeCreators key, threaded to
    ``fetch_transcripts_parallel`` so the SC fallback covers backfill survivors
    that yt-dlp can't fetch. None preserves keyless behavior.
    """
    limit = TRANSCRIPT_LIMITS.get(depth, TRANSCRIPT_LIMITS["default"])
    if limit <= 0 or not items or not is_ytdlp_installed():
        return
    have = sum(
        1 for it in items
        if it.metadata.get("transcript_highlights") or it.metadata.get("transcript_snippet")
    )
    need = limit - have
    if need <= 0:
        return
    missing = [
        it for it in items
        if it.item_id
        and not it.metadata.get("transcript_highlights")
        and not it.metadata.get("transcript_snippet")
        and not it.metadata.get("captions_disabled")
    ]
    attempts = missing[: need * 3]
    if not attempts:
        return
    _log(f"Backfilling transcripts for {len(attempts)} finalized videos (target: {need})")
    captions_disabled: Set[str] = set()
    transcripts = fetch_transcripts_parallel(
        [it.item_id for it in attempts],
        out_captions_disabled=captions_disabled,
        token=token,
    )
    for it in attempts:
        if it.item_id in captions_disabled:
            it.metadata["captions_disabled"] = True
            continue
        transcript = transcripts.get(it.item_id)
        if not transcript:
            continue
        it.metadata["transcript_snippet"] = transcript
        highlights = extract_transcript_highlights(transcript, topic)
        if highlights:
            it.metadata["transcript_highlights"] = highlights
        if not it.snippet:
            it.snippet = " ".join(transcript.split()[:80])


def _transcript_candidate_sort_key(item: dict) -> tuple:
    """Sort key for transcript candidate selection.

    Combines views with recency so that recent videos (which survive
    strict_recent freshness pruning) are prioritised over old high-view
    videos whose transcripts would be discarded downstream.
    """
    views = item.get("engagement", {}).get("views", 0) or 0
    recency = dates.recency_score(item.get("date", ""))
    return (views, recency)


def _is_in_date_window(item: Dict[str, Any], from_date: str, to_date: str) -> bool:
    date = str(item.get("date") or "")
    return bool(date) and from_date <= date <= to_date


def _strict_window_filter(
    items: List[Dict[str, Any]],
    from_date: str,
    to_date: str,
) -> List[Dict[str, Any]]:
    return [item for item in items if _is_in_date_window(item, from_date, to_date)]


def _prefer_search_error(current: Optional[str], new: str) -> str:
    """Keep the most actionable search failure across multi-query merges."""
    if current is None:
        return new
    priority = ("timed out", "timeout", "429", "bot")

    def _rank(text: str) -> int:
        lower = text.lower()
        for index, marker in enumerate(priority):
            if marker in lower:
                return index
        return len(priority)

    return new if _rank(new) < _rank(current) else current


def _csv_tokens(value: Optional[str], default: List[str], allowed: Set[str]) -> List[str]:
    raw_tokens = default if not value else [token.strip() for token in value.split(",")]
    tokens: List[str] = []
    for token in raw_tokens:
        if not token:
            continue
        canonical = token
        lower_map = {item.lower(): item for item in allowed}
        canonical = lower_map.get(token.lower(), canonical)
        if canonical not in allowed or canonical in tokens:
            continue
        tokens.append(canonical)
    return tokens or list(default)


def _api_window_bounds(from_date: str, to_date: str) -> Tuple[str, str]:
    """Return UTC day-granular YouTube API bounds, with ``to_date`` exclusive."""
    start = _date.fromisoformat(from_date)
    end = _date.fromisoformat(to_date) + _timedelta(days=1)
    return f"{start.isoformat()}T00:00:00Z", f"{end.isoformat()}T00:00:00Z"


_ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def _iso8601_duration_seconds(value: str) -> Optional[int]:
    match = _ISO_DURATION_RE.match(value or "")
    if not match:
        return None
    parts = {key: int(raw) if raw else 0 for key, raw in match.groupdict().items()}
    return (
        parts["days"] * 86_400
        + parts["hours"] * 3_600
        + parts["minutes"] * 60
        + parts["seconds"]
    )


def _parse_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _api_get_json(url: str, params: Dict[str, Any], api_key: str, *, timeout: int = 30) -> Dict[str, Any]:
    clean_params = {key: value for key, value in params.items() if value not in (None, "")}
    clean_params["key"] = api_key
    full_url = f"{url}?{urllib.parse.urlencode(clean_params)}"
    req = urllib.request.Request(
        full_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "last30days-youtube-data-api/1.0",
        },
    )
    _YOUTUBE_API_LIMITER.acquire()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        detail = body[:240].replace(api_key, "<redacted>")
        raise RuntimeError(f"HTTP Error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(str(exc).replace(api_key, "<redacted>")) from exc

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("invalid YouTube API JSON response") from exc


def _youtube_api_search_page(
    *,
    api_key: str,
    query: str,
    order: str,
    duration: str,
    published_after: str,
    published_before: str,
    page_token: Optional[str] = None,
) -> Dict[str, Any]:
    params = {
        "part": "snippet",
        "type": "video",
        "q": query,
        "order": order,
        "videoDuration": duration,
        "publishedAfter": published_after,
        "publishedBefore": published_before,
        "maxResults": _YOUTUBE_API_MAX_RESULTS,
        "relevanceLanguage": "en",
        "regionCode": "US",
        "safeSearch": "none",
        "pageToken": page_token,
        "fields": (
            "nextPageToken,items(id/videoId,"
            "snippet(publishedAt,channelId,channelTitle,title,description,liveBroadcastContent))"
        ),
    }
    return _api_get_json(_YOUTUBE_API_SEARCH_URL, params, api_key)


def _youtube_api_videos(api_key: str, video_ids: List[str]) -> List[Dict[str, Any]]:
    if not video_ids:
        return []
    params = {
        "part": "snippet,contentDetails,statistics",
        "id": ",".join(video_ids),
        "maxResults": _YOUTUBE_API_MAX_RESULTS,
        "fields": (
            "items(id,snippet(publishedAt,channelId,channelTitle,title,description,"
            "liveBroadcastContent),contentDetails(duration),"
            "statistics(viewCount,likeCount,commentCount))"
        ),
    }
    data = _api_get_json(_YOUTUBE_API_VIDEOS_URL, params, api_key)
    return list(data.get("items") or [])


def _published_age_days(published_at: str, to_date: str) -> float:
    try:
        published = _datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        end = _datetime.combine(
            _date.fromisoformat(to_date) + _timedelta(days=1),
            _datetime.min.time(),
            tzinfo=_timezone.utc,
        )
        return max(0.0, (end - published.astimezone(_timezone.utc)).total_seconds() / 86_400.0)
    except (TypeError, ValueError):
        return 0.0


def _api_candidate_sort_key(item: Dict[str, Any], topic: str, to_date: str) -> Tuple[float, float, float, float, float]:
    views = item.get("engagement", {}).get("views", 0) or 0
    comments = item.get("engagement", {}).get("comments", 0) or 0
    age_days = _published_age_days(str(item.get("published_at") or ""), to_date)
    matured_velocity = 0.0 if age_days < 1.0 else math.log1p(views / max(age_days, 1.0))
    return (
        float(item.get("relevance") or _compute_relevance(topic, item.get("title", ""))),
        matured_velocity,
        math.log1p(comments),
        math.log1p(views),
        dates.recency_score(item.get("date", "")),
    )


def _normalize_api_video(
    video: Dict[str, Any],
    *,
    topic: str,
    discovery_order: str,
    discovery_duration: str,
) -> Optional[Dict[str, Any]]:
    video_id = str(video.get("id") or "")
    if not video_id:
        return None
    snippet = video.get("snippet") or {}
    if str(snippet.get("liveBroadcastContent") or "").lower() in {"live", "upcoming"}:
        return None
    content = video.get("contentDetails") or {}
    stats = video.get("statistics") or {}
    title = str(snippet.get("title") or "")
    description = str(snippet.get("description") or "")[:500]
    published_at = str(snippet.get("publishedAt") or "")
    date_str = published_at[:10] if len(published_at) >= 10 else None
    duration_seconds = _iso8601_duration_seconds(str(content.get("duration") or ""))
    channel_name = str(snippet.get("channelTitle") or "")
    return {
        "video_id": video_id,
        "title": title,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "channel_name": channel_name,
        "channel_id": str(snippet.get("channelId") or ""),
        "date": date_str,
        "published_at": published_at,
        "engagement": {
            "views": _parse_int(stats.get("viewCount")),
            "likes": _parse_int(stats.get("likeCount")),
            "comments": _parse_int(stats.get("commentCount")),
        },
        "duration": duration_seconds,
        "duration_seconds": duration_seconds,
        "duration_bucket": discovery_duration,
        "relevance": _compute_relevance(topic, f"{title} {description}"),
        "why_relevant": f"YouTube Data API: {title[:60] or topic}",
        "description": description,
        "discovery_backend": "youtube_data_api",
        "discovery_order": discovery_order,
        "discovery_duration": discovery_duration,
    }


def _rate_limited_status(status: Dict[str, Any]) -> bool:
    return bool(status.get("ytdlp_error")) and classify_run_failure(str(status["ytdlp_error"])) == health.RATE_LIMITED


def fetch_transcripts_batched_until_rate_limited(
    video_ids: List[str],
    *,
    batch_size: int = 2,
    out_captions_disabled: Optional[Set[str]] = None,
    token: Optional[str] = None,
) -> Tuple[Dict[str, Optional[str]], Dict[str, Any]]:
    """Fetch transcripts in small batches and stop after a YouTube 429/bot gate.

    This keeps the normal process-wide yt-dlp concurrency cap, but avoids
    submitting an arbitrarily large batch after the first hard rate-limit signal.
    """
    results: Dict[str, Optional[str]] = {}
    statuses: Dict[str, Dict[str, Any]] = {}
    if not video_ids:
        return results, {"attempted": 0, "rate_limited": False, "failures": 0}

    batch_size = max(1, min(batch_size, _YTDLP_MAX_CONCURRENT))
    _log(f"Fetching transcripts for up to {len(video_ids)} API-discovered videos")
    rate_limited = False

    with tempfile.TemporaryDirectory() as temp_dir:
        for start in range(0, len(video_ids), batch_size):
            batch = video_ids[start:start + batch_size]
            statuses.update({vid: {} for vid in batch})
            with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                futures = {
                    http.submit_with_context(
                        executor, fetch_transcript, vid, temp_dir, statuses[vid], token,
                    ): vid
                    for vid in batch
                }
                for future in as_completed(futures):
                    vid = futures[future]
                    try:
                        results[vid] = future.result()
                    except OSError as exc:
                        _log(f"Transcript fetch error for {vid}: {exc}")
                        results[vid] = None
                    except Exception as exc:
                        _log(f"Unexpected transcript error for {vid}: {type(exc).__name__}: {exc}")
                        results[vid] = None
            if any(_rate_limited_status(statuses[vid]) for vid in batch):
                rate_limited = True
                _log("Stopping YouTube transcript fetches after rate-limit signal")
                break

    if out_captions_disabled is not None:
        for vid, st in statuses.items():
            if st.get("no_caption_tracks"):
                out_captions_disabled.add(vid)

    attempted = len(statuses)
    got = sum(1 for value in results.values() if value)
    failures = sum(1 for value in results.values() if value is None)
    _log(f"Got transcripts for {got}/{attempted} API-discovered videos ({failures} failed)")
    return results, {
        "attempted": attempted,
        "rate_limited": rate_limited,
        "failures": failures,
    }


def search_and_transcribe_data_api(
    topic: str,
    from_date: str,
    to_date: str,
    depth: str = "default",
    *,
    api_key: Optional[str],
    token: Optional[str] = None,
    strict_window: bool = False,
    max_transcript_candidates: Optional[int] = None,
    search_orders: Optional[str] = None,
    video_durations: Optional[str] = None,
    max_search_calls: Optional[int] = None,
) -> Dict[str, Any]:
    """YouTube Data API discovery with yt-dlp transcript extraction.

    The API is used only to discover and enrich video metadata. Transcript
    extraction still uses the existing yt-dlp/direct/SC cascade so we avoid
    caption API OAuth scope and keep one transcript path.
    """
    if not api_key:
        return {"items": [], "error": "YOUTUBE_API_KEY not configured"}

    orders = _csv_tokens(search_orders, ["date", "relevance"], _YOUTUBE_API_SEARCH_ORDERS)
    durations = _csv_tokens(video_durations, ["medium", "long"], _YOUTUBE_API_VIDEO_DURATIONS)
    call_budget = max_search_calls or _YOUTUBE_API_DEFAULT_MAX_SEARCH_CALLS
    call_budget = min(_YOUTUBE_API_SEARCH_DAILY_CALL_CAP, max(1, int(call_budget)))
    published_after, published_before = _api_window_bounds(from_date, to_date)
    api_query = topic.strip()
    seen_ids: Set[str] = set()
    discovered: List[Tuple[str, str, str]] = []
    search_calls = 0
    search_error: Optional[str] = None

    _log(
        "Searching YouTube Data API for "
        f"'{api_query}' (orders={','.join(orders)}, durations={','.join(durations)}, "
        f"max_search_calls={call_budget})"
    )

    for order in orders:
        for duration in durations:
            if search_calls >= call_budget:
                break
            try:
                data = _youtube_api_search_page(
                    api_key=api_key,
                    query=api_query,
                    order=order,
                    duration=duration,
                    published_after=published_after,
                    published_before=published_before,
                )
                search_calls += 1
            except Exception as exc:
                search_error = _prefer_search_error(search_error, str(exc))
                continue
            for entry in data.get("items") or []:
                video_id = str((entry.get("id") or {}).get("videoId") or "")
                if not video_id or video_id in seen_ids:
                    continue
                snippet = entry.get("snippet") or {}
                if str(snippet.get("liveBroadcastContent") or "").lower() in {"live", "upcoming"}:
                    continue
                seen_ids.add(video_id)
                discovered.append((video_id, order, duration))
        if search_calls >= call_budget:
            break

    if not discovered:
        payload: Dict[str, Any] = {"items": []}
        if search_error:
            payload["error"] = search_error
        return payload

    order_by_id = {video_id: order for video_id, order, _duration in discovered}
    duration_by_id = {video_id: duration for video_id, _order, duration in discovered}
    videos: List[Dict[str, Any]] = []
    video_ids = [video_id for video_id, _order, _duration in discovered]
    for start in range(0, len(video_ids), 50):
        chunk = video_ids[start:start + 50]
        try:
            videos.extend(_youtube_api_videos(api_key, chunk))
        except Exception as exc:
            search_error = _prefer_search_error(search_error, str(exc))

    items = [
        item
        for item in (
            _normalize_api_video(
                video,
                topic=api_query,
                discovery_order=order_by_id.get(str(video.get("id") or ""), ""),
                discovery_duration=duration_by_id.get(str(video.get("id") or ""), ""),
            )
            for video in videos
        )
        if item is not None
    ]
    if strict_window:
        before = len(items)
        items = _strict_window_filter(items, from_date, to_date)
        if before != len(items):
            _log(f"YouTube Data API strict window pruned {before - len(items)} videos")
    items.sort(key=lambda item: _api_candidate_sort_key(item, api_query, to_date), reverse=True)

    transcript_limit = TRANSCRIPT_LIMITS.get(depth, TRANSCRIPT_LIMITS["default"])
    if transcript_limit <= 0 or not items:
        for item in items:
            item["transcript_snippet"] = ""
            item["transcript_highlights"] = []
        payload = {"items": items}
        if search_error:
            payload["error"] = search_error
        return payload

    default_attempts = transcript_limit * 3
    attempt_count = min(len(items), max_transcript_candidates or default_attempts)
    candidates = sorted(
        items,
        key=lambda item: _api_candidate_sort_key(item, api_query, to_date),
        reverse=True,
    )[:attempt_count]
    captions_disabled: Set[str] = set()
    transcripts, transcript_summary = fetch_transcripts_batched_until_rate_limited(
        [item["video_id"] for item in candidates],
        out_captions_disabled=captions_disabled,
        token=token,
    )

    _TRANSCRIPT_FETCH_STATS["attempts"] += transcript_summary["attempted"]
    _TRANSCRIPT_FETCH_STATS["failures"] += transcript_summary["failures"]
    if transcript_summary["rate_limited"]:
        _TRANSCRIPT_FETCH_STATS["rate_limited"] += 1
    for item in items:
        vid = item["video_id"]
        if vid in captions_disabled:
            item["captions_disabled"] = True
        transcript = transcripts.get(vid)
        if transcript:
            item["transcript_snippet"] = transcript
            item["transcript_highlights"] = extract_transcript_highlights(transcript, api_query)
        else:
            item["transcript_snippet"] = ""
            item["transcript_highlights"] = []

    payload = {
        "items": items,
        "api_summary": {
            "backend": "youtube_data_api",
            "query": api_query,
            "orders": orders,
            "video_durations": durations,
            "search_calls": search_calls,
            "videos_discovered": len(discovered),
            "videos_enriched": len(items),
            "transcript_attempts": transcript_summary["attempted"],
            "transcript_rate_limited": transcript_summary["rate_limited"],
        },
    }
    if transcript_summary["rate_limited"]:
        payload["error"] = "YouTube transcript fetch rate-limited; stopped further transcript attempts"
    elif search_error:
        payload["error"] = search_error
    return payload


def _strict_search_candidate_target(
    depth: str,
    max_transcript_candidates: Optional[int],
) -> int:
    """Fresh candidate count needed before strict-mode query expansion can stop.

    Transcript attempt budget and search sufficiency are separate controls: a
    daily run may be allowed to fetch several transcripts, but two fresh
    candidates are enough evidence to skip lower-value expanded variants.
    """
    if max_transcript_candidates is not None:
        budget = int(max_transcript_candidates)
    else:
        budget = TRANSCRIPT_LIMITS.get(depth, TRANSCRIPT_LIMITS["default"])
    return max(1, min(budget, 2))


def search_and_transcribe(
    topic: str,
    from_date: str,
    to_date: str,
    depth: str = "default",
    token: Optional[str] = None,
    strict_window: bool = False,
    max_transcript_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    """Full YouTube search: find videos, then fetch transcripts for top results.

    Uses expand_youtube_queries() to generate multiple search queries,
    runs yt-dlp for each, and merges/deduplicates results by video ID.

    Args:
        topic: Search topic
        from_date: Start date (YYYY-MM-DD)
        to_date: End date (YYYY-MM-DD)
        depth: 'quick', 'default', or 'deep'
        token: Optional ScrapeCreators key for the per-video transcript
            fallback (threaded to fetch_transcripts_parallel).
        strict_window: When true, drop videos outside [from_date, to_date]
            before fetching transcripts.
        max_transcript_candidates: Optional hard cap on transcript attempts.

    Returns:
        Dict with 'items' list. Each item has a 'transcript_snippet' field.
    """
    # Step 1: Multi-query search — run yt-dlp for each expanded query
    queries = expand_youtube_queries(topic, depth)
    if strict_window:
        queries = queries[:2]
    seen_ids: Set[str] = set()
    items: List[Dict[str, Any]] = []
    search_error: Optional[str] = None
    strict_candidate_target = _strict_search_candidate_target(depth, max_transcript_candidates)
    for index, q in enumerate(queries, start=1):
        search_result = search_youtube(q, from_date, to_date, depth)
        err = search_result.get("error")
        if err:
            search_error = _prefer_search_error(search_error, str(err))
        for item in search_result.get("items", []):
            vid = item.get("video_id", "")
            if vid and vid not in seen_ids:
                seen_ids.add(vid)
                items.append(item)
        if strict_window:
            strict_count = len(_strict_window_filter(items, from_date, to_date))
            if strict_count >= strict_candidate_target:
                _log(
                    "Strict YouTube window reached "
                    f"{strict_count} candidate(s) after {index}/{len(queries)} "
                    "searches; skipping remaining variants"
                )
                break

    # Sort merged results by views descending
    items.sort(key=lambda x: x.get("engagement", {}).get("views") or 0, reverse=True)

    if strict_window and items:
        original_count = len(items)
        items = _strict_window_filter(items, from_date, to_date)
        _log(
            f"Strict YouTube window kept {len(items)}/{original_count} videos "
            f"between {from_date} and {to_date}"
        )

    if not items:
        return {"items": [], **({"error": search_error} if search_error else {})}

    # Step 2: Fetch transcripts for top videos.
    # Sort candidates by a combination of views and recency so that recent
    # videos (which survive strict_recent pruning) are not starved of
    # transcript budget by older high-view-count outliers.
    # Try more candidates than the limit because some videos (music videos,
    # short clips) lack captions. Attempt up to 3x the limit so we have a
    # good chance of reaching the target number of successful transcripts.
    transcript_limit = TRANSCRIPT_LIMITS.get(depth, TRANSCRIPT_LIMITS["default"])
    transcripts: Dict[str, Optional[str]] = {}
    captions_disabled_ids: Set[str] = set()
    if transcript_limit > 0:
        attempt_count = min(len(items), transcript_limit * 3)
        if max_transcript_candidates is not None:
            attempt_count = min(attempt_count, max(0, int(max_transcript_candidates)))
        transcript_candidates = sorted(
            items, key=_transcript_candidate_sort_key, reverse=True,
        )
        candidate_ids = [item["video_id"] for item in transcript_candidates[:attempt_count]]
        _log(f"Fetching transcripts for up to {attempt_count} videos (target: {transcript_limit}): {candidate_ids}")
        transcripts = fetch_transcripts_parallel(
            candidate_ids, out_captions_disabled=captions_disabled_ids,
            token=token,
        )
        # Record fetch outcomes (captions-disabled videos can never succeed,
        # so they don't count as failures) for the stale-yt-dlp nudge.
        _TRANSCRIPT_FETCH_STATS["attempts"] += len(candidate_ids)
        _TRANSCRIPT_FETCH_STATS["failures"] += sum(
            1 for vid in candidate_ids
            if not transcripts.get(vid) and vid not in captions_disabled_ids
        )
    else:
        _log(f"Transcript limit is 0 for depth={depth}, skipping transcript fetch")

    # Step 3: Attach transcripts and extract highlights. Mark captions_disabled
    # so quality_nudge can subtract those videos from the degraded-ratio
    # denominator (uploader-disabled captions can never produce a transcript;
    # counting them was producing false-positive stale-yt-dlp nudges).
    core_topic = _extract_core_subject(topic)
    for item in items:
        vid = item["video_id"]
        transcript = transcripts.get(vid)
        item["transcript_snippet"] = transcript or ""
        item["transcript_highlights"] = extract_transcript_highlights(
            transcript or "", core_topic,
        )
        item["captions_disabled"] = vid in captions_disabled_ids

    result: Dict[str, Any] = {"items": items}
    if search_error and not strict_window:
        # Non-strict/baseline runs still need to expose partial coverage when
        # one variant fails but another returns items. Strict daily runs make
        # variant coverage intentionally bounded, so recovered hits are OK.
        result["error"] = search_error
    return result


def parse_youtube_response(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse YouTube search response to normalized format.

    Returns:
        List of item dicts ready for normalization.
    """
    return response.get("items", [])


# ---------------------------------------------------------------------------
# ScrapeCreators YouTube API support
# ---------------------------------------------------------------------------

SCRAPECREATORS_YT_BASE = "https://api.scrapecreators.com/v1/youtube"


def _total_engagement(item: Dict[str, Any]) -> int:
    """Combined engagement score for ranking which videos to enrich."""
    eng = item.get("engagement", {})
    views = eng.get("views", 0) or 0
    likes = eng.get("likes", 0) or 0
    comments = eng.get("comments", 0) or 0
    return views + likes + comments


def enrich_with_comments(
    items: List[Dict[str, Any]],
    token: str,
    max_videos: int = 3,
    max_comments: int = 5,
) -> List[Dict[str, Any]]:
    """Enrich top YouTube videos with comment data from ScrapeCreators.

    For the top N videos by engagement, fetches comments via the SC API
    and attaches them as a ``top_comments`` field on each item.

    Args:
        items: YouTube items from search_and_transcribe() or search_youtube_sc()
        token: ScrapeCreators API key
        max_videos: How many videos to enrich with comments
        max_comments: Max comments to keep per video

    Returns:
        Items list (mutated in place) with top_comments added to enriched items.
    """
    if not items or max_videos <= 0:
        return items
    # yt-dlp needs no key, so an empty token is only fatal when it is absent too.
    if not token and not is_ytdlp_installed():
        return items

    ranked = sorted(items, key=_total_engagement, reverse=True)
    top_items = ranked[:max_videos]
    _log(f"Enriching comments for {len(top_items)} YouTube videos")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _enrich_one(item: dict) -> bool:
        video_id = item.get("video_id", "")
        if not video_id:
            return False
        try:
            comments = _fetch_video_comments(video_id, token, max_comments)
            if comments:
                item["top_comments"] = comments
                return True
        except Exception as exc:
            _log(f"Comment enrichment failed for {video_id}: {exc}")
        return False

    enriched_count = 0
    with ThreadPoolExecutor(max_workers=min(4, len(top_items))) as executor:
        futures = {http.submit_with_context(executor, _enrich_one, item): item for item in top_items}
        for future in as_completed(futures):
            if future.result():
                enriched_count += 1

    _log(f"Enriched {enriched_count}/{len(top_items)} videos with comments")
    return items


def _ytdlp_comments_result(
    video_id: str,
    max_comments: int = 5,
) -> tuple[List[Dict[str, Any]], bool]:
    """Fetch top comments via yt-dlp, returning ``(comments, ran_cleanly)``.

    The bool distinguishes "yt-dlp succeeded, this video simply has no
    comments" (True, []) from "yt-dlp was absent or errored" (False, []), so
    the caller only spends a ScrapeCreators credit on a genuine failure — not
    on a video that legitimately has zero comments. Mirrors the transcript
    path, which is likewise careful not to bill SC for a caption-less video.

    Comments are sorted by top so a low ``max_comments`` still returns the
    highest-voted ones rather than an arbitrary slice.
    """
    if not is_ytdlp_installed():
        return [], False

    cmd = _wrap_ytdlp_cmd([
        "yt-dlp",
        "--write-comments",
        "--skip-download",
        "--dump-single-json",
        "--no-warnings",
        "--ignore-config",
        "--extractor-args",
        f"youtube:comment_sort=top;max_comments={max_comments},all,{max_comments}",
        f"https://www.youtube.com/watch?v={video_id}",
    ])

    try:
        result = _run_ytdlp(cmd, timeout=_COMMENT_TIMEOUT)
    except Exception as exc:
        _log(f"yt-dlp comment fetch failed for {video_id}: {exc}")
        return [], False

    if result.returncode != 0 or not result.stdout:
        _log(f"yt-dlp comment fetch failed for {video_id} (exit {result.returncode})")
        return [], False

    try:
        payload = json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        _log(f"yt-dlp comment JSON parse failed for {video_id}: {exc}")
        return [], False

    comments = []
    for c in (payload.get("comments") or [])[:max_comments]:
        text = c.get("text") or ""
        if not text:
            continue
        comments.append({
            "author": c.get("author") or "",
            "text": text[:400],
            "likes": c.get("like_count") or 0,
            "date": c.get("_time_text") or "",
        })
    return comments, True


def _fetch_video_comments_ytdlp(
    video_id: str,
    max_comments: int = 5,
) -> List[Dict[str, Any]]:
    """Comments for a video via yt-dlp (free, keyless), or [] on any failure.

    Thin list-returning wrapper over ``_ytdlp_comments_result`` for callers
    that don't need to tell a clean empty result from a failure.
    """
    return _ytdlp_comments_result(video_id, max_comments)[0]


def _fetch_video_comments(
    video_id: str,
    token: str,
    max_comments: int = 5,
) -> List[Dict[str, Any]]:
    """Fetch comments for one video, preferring the free yt-dlp path.

    yt-dlp is tried first because it is keyless and costs nothing.
    ScrapeCreators stays as the backstop for when yt-dlp is absent or gets
    throttled, and is only called when a token is actually configured.

    Args:
        video_id: YouTube video ID
        token: ScrapeCreators API key (may be empty — yt-dlp needs none)
        max_comments: Maximum comments to return

    Returns:
        List of comment dicts with author, text, likes, date.
    """
    ytdlp_comments, ran_cleanly = _ytdlp_comments_result(video_id, max_comments)
    if ytdlp_comments:
        return ytdlp_comments
    # Clean run with no comments -> the video simply has none. Don't spend an
    # SC credit chasing comments that aren't there; only fall back on failure.
    if ran_cleanly:
        return []

    if not token:
        return []

    video_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        data = http.get(
            f"{SCRAPECREATORS_YT_BASE}/video/comments",
            params={"url": video_url},
            headers=http.scrapecreators_headers(token),
            timeout=30,
            retries=2,
        )
    except Exception as exc:
        _log(f"Comment fetch error for {video_id}: {exc}")
        return []

    raw_comments = data.get("comments", data.get("data", []))
    comments = []
    for c in raw_comments[:max_comments]:
        text = c.get("text") or c.get("body") or c.get("content", "")
        if not text:
            continue

        # SC returns author as {"name": "@handle", ...}; legacy mocks may pass a string.
        author = c.get("author") or c.get("author_name", "")
        if isinstance(author, dict):
            author = author.get("name") or author.get("handle") or ""

        # SC nests likes under engagement.likes; legacy shapes used top-level keys.
        engagement = c.get("engagement") or {}
        likes = c.get("likes")
        if likes is None:
            likes = engagement.get("likes", 0) if isinstance(engagement, dict) else 0
        if not likes:
            likes = c.get("vote_count", 0)

        date = (
            c.get("date")
            or c.get("published_at")
            or c.get("publishedTime")
            or c.get("publishedTimeText", "")
        )

        comments.append({
            "author": author,
            "text": text[:400],
            "likes": likes,
            "date": date,
        })

    return comments


def search_youtube_sc(
    topic: str,
    from_date: str,
    to_date: str,
    depth: str = "default",
    token: str = None,
    strict_window: bool = False,
    max_transcript_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    """Search YouTube via ScrapeCreators API (fallback when yt-dlp is unavailable).

    Uses SC keyword search to find videos and SC transcript endpoint to
    fetch transcripts. Called by pipeline.py when yt-dlp fails.

    Args:
        topic: Search topic
        from_date: Start date (YYYY-MM-DD)
        to_date: End date (YYYY-MM-DD)
        depth: 'quick', 'default', or 'deep'
        token: ScrapeCreators API key
        strict_window: When true, drop videos outside [from_date, to_date]
            before fetching transcripts.
        max_transcript_candidates: Optional hard cap on transcript attempts.

    Returns:
        Dict with 'items' list of video metadata dicts.
    """
    if not token:
        return {"items": [], "error": "No SCRAPECREATORS_API_KEY configured"}

    count = DEPTH_CONFIG.get(depth, DEPTH_CONFIG["default"])
    core_topic = _extract_core_subject(topic)
    _log(f"Searching YouTube via ScrapeCreators for '{core_topic}' (depth={depth})")

    # Step 1: Search
    raw_items = _sc_youtube_search(core_topic, token)
    if not raw_items:
        _log("SC YouTube search returned 0 results")
        return {"items": []}

    # Parse into normalized items
    items = []
    for i, raw in enumerate(raw_items[:count]):
        video_id = (
            raw.get("id") or raw.get("video_id") or raw.get("videoId") or ""
        )
        title = raw.get("title", "")
        channel = raw.get("channel") or raw.get("channel_name") or raw.get("uploader", "")
        description = str(raw.get("description", ""))[:500]
        view_count = raw.get("view_count") or raw.get("views", 0)
        like_count = raw.get("like_count") or raw.get("likes", 0)
        comment_count = raw.get("comment_count") or raw.get("comments", 0)

        # Date: try multiple field names
        date_str = raw.get("upload_date") or raw.get("date") or raw.get("published_at", "")
        if date_str and len(date_str) == 8 and date_str.isdigit():
            date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        elif date_str and "T" in date_str:
            date_str = date_str[:10]

        url = raw.get("url", "")
        if not url and video_id:
            url = f"https://www.youtube.com/watch?v={video_id}"

        items.append({
            "video_id": video_id,
            "title": title,
            "url": url,
            "channel_name": channel,
            "date": date_str if date_str else None,
            "engagement": {
                "views": view_count or 0,
                "likes": like_count or 0,
                "comments": comment_count or 0,
            },
            "duration": raw.get("duration"),
            "relevance": _compute_relevance(core_topic, f"{title} {description}"),
            "why_relevant": f"YouTube: {title[:60]}" if title else f"YouTube: {core_topic}",
            "description": description,
        })

    # Soft date filter
    recent = [i for i in items if i["date"] and i["date"] >= from_date]
    if len(recent) >= 3:
        items = recent
        _log(f"Found {len(items)} videos within date range")
    else:
        _log(f"Found {len(items)} videos ({len(recent)} within date range, keeping all)")

    # Sort by views
    items.sort(key=lambda x: x["engagement"]["views"], reverse=True)

    if strict_window and items:
        original_count = len(items)
        items = _strict_window_filter(items, from_date, to_date)
        _log(
            f"Strict YouTube window kept {len(items)}/{original_count} SC videos "
            f"between {from_date} and {to_date}"
        )

    # Step 2: Fetch transcripts for top videos
    transcript_limit = TRANSCRIPT_LIMITS.get(depth, TRANSCRIPT_LIMITS["default"])
    if transcript_limit > 0 and items:
        attempt_count = min(len(items), transcript_limit * 3)
        if max_transcript_candidates is not None:
            attempt_count = min(attempt_count, max(0, int(max_transcript_candidates)))
        # Same in-window-first ordering as search_and_transcribe(): don't let
        # an out-of-window back-catalog (kept by the soft date filter above)
        # consume the transcript budget of videos the freshness scorer keeps.
        in_window = [i for i in items if _is_in_date_window(i, from_date, to_date)]
        out_of_window = [i for i in items if not _is_in_date_window(i, from_date, to_date)]
        _log(f"Fetching SC transcripts for up to {attempt_count} videos (target: {transcript_limit})")
        for item in (in_window + out_of_window)[:attempt_count]:
            vid = item["video_id"]
            if not vid:
                continue
            transcript = _sc_fetch_transcript(vid, token)
            item["transcript_snippet"] = transcript or ""
            item["transcript_highlights"] = extract_transcript_highlights(
                transcript or "", core_topic,
            )
    else:
        for item in items:
            item["transcript_snippet"] = ""
            item["transcript_highlights"] = []

    _log(f"SC YouTube: {len(items)} videos returned")
    return {"items": items}


def _sc_youtube_search(keyword: str, token: str) -> List[Dict[str, Any]]:
    """Call ScrapeCreators YouTube search endpoint.

    Args:
        keyword: Search keyword
        token: ScrapeCreators API key

    Returns:
        List of raw video dicts from the API.
    """
    try:
        # SC's /v1/youtube/search rejects ?keyword= with HTTP 400; the canonical
        # parameter for that endpoint is `query`. Other SC endpoints use their
        # own per-endpoint param names so this was the lone outlier.
        data = http.get(
            f"{SCRAPECREATORS_YT_BASE}/search",
            params={"query": keyword},
            headers=http.scrapecreators_headers(token),
            timeout=30,
            retries=2,
        )
        return data.get("videos", data.get("data", data.get("items", [])))
    except Exception as exc:
        _log(f"SC YouTube search error: {exc}")
        return []


def _sc_segment_text(seg: Any) -> str:
    """Extract caption text from a ScrapeCreators transcript segment.

    The transcript endpoint returns a list of segment dicts
    (``{text, startMs, endMs}``); older/simpler shapes return plain strings.
    Pull the ``text`` field for dicts so segment metadata is not stringified
    into the output (``{'text': ...}`` garbage).
    """
    if isinstance(seg, dict):
        # `or ""` (not a get default): a present-but-null `text` returns None,
        # which would stringify to the literal "None" for silent/music segments.
        return str(seg.get("text") or "")
    return str(seg)


def _warn_low_sc_credits(data: Dict[str, Any]) -> None:
    """Surface a low-credit warning from a ScrapeCreators response, if present."""
    credits = data.get("credits_remaining")
    if isinstance(credits, (int, float)) and not isinstance(credits, bool):
        if credits < _SC_LOW_CREDIT_THRESHOLD:
            _log(f"ScrapeCreators credits low: {int(credits)} remaining "
                 f"(below {_SC_LOW_CREDIT_THRESHOLD})")


def _sc_fetch_transcript(video_id: str, token: str) -> Optional[str]:
    """Fetch transcript for a YouTube video via ScrapeCreators.

    Args:
        video_id: YouTube video ID
        token: ScrapeCreators API key

    Returns:
        Plaintext transcript string, or None if unavailable.
    """
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        # Isolate SC transcript fetch errors from the pipeline-level
        # capture_failures() context.
        with http.capture_failures() as _tf:
            data = http.get(
                f"{SCRAPECREATORS_YT_BASE}/video/transcript",
                params={"url": video_url},
                headers=http.scrapecreators_headers(token),
                timeout=30,
                retries=1,
            )
    except Exception as exc:
        _log(f"SC transcript error for {video_id}: {exc}")
        return None

    _warn_low_sc_credits(data)

    transcript = data.get("transcript")
    if not transcript:
        return None

    if isinstance(transcript, list):
        transcript = " ".join(_sc_segment_text(seg) for seg in transcript).strip()

    # Clean VTT formatting if present
    transcript = _clean_vtt(transcript)

    # Truncate to max words
    words = transcript.split()
    if len(words) > TRANSCRIPT_MAX_WORDS:
        transcript = " ".join(words[:TRANSCRIPT_MAX_WORDS]) + "..."

    return transcript if transcript else None
