from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import parse_qs, urlparse

import requests

from src.models import CommentRecord, VideoItem

logger = logging.getLogger(__name__)

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_fixture.json"
DEFAULT_TIMEOUT_SEC = 10


class LiveIngestionError(RuntimeError):
    """Raised when live YouTube ingestion fails in live-only mode."""


def extract_video_id(url_or_id: str) -> Optional[str]:
    raw = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw

    parsed = urlparse(raw)
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            candidate = qs["v"][0]
            return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            candidate = parts[1]
            return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    return None


def load_fixture(fixture_path: Optional[Path] = None) -> List[VideoItem]:
    path = fixture_path or DEFAULT_FIXTURE_PATH
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return [VideoItem.model_validate({**row, "source": "fixture"}) for row in payload]


class YouTubeIngestor:
    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_sec: Optional[int] = None,
        fixture_path: Optional[Path] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("YOUTUBE_API_KEY", "").strip()
        self.timeout_sec = timeout_sec or int(os.getenv("YOUTUBE_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
        self.fixture_path = fixture_path or DEFAULT_FIXTURE_PATH

    def fetch_video(self, url_or_id: str, allow_fixture_fallback: bool = False) -> VideoItem:
        video_id = extract_video_id(url_or_id)
        if not video_id:
            raise ValueError(f"Invalid YouTube URL or Video ID: {url_or_id!r}")

        if not self.api_key:
            if not allow_fixture_fallback:
                raise LiveIngestionError("YOUTUBE_API_KEY missing in .env; cannot run live ingestion.")
            return self._fallback_from_fixture(video_id)

        try:
            metadata = self._get_video_metadata(video_id)
            comments = self._get_top_comments(video_id)
            snippet = metadata.get("snippet", {})
            stats = metadata.get("statistics", {})
            return VideoItem(
                video_id=video_id,
                url=f"https://www.youtube.com/watch?v={video_id}",
                title=snippet.get("title", ""),
                description=snippet.get("description", ""),
                channel_title=snippet.get("channelTitle", "unknown"),
                language=snippet.get("defaultAudioLanguage")
                or snippet.get("defaultLanguage")
                or "unknown",
                published_at=snippet.get("publishedAt"),
                view_count=int(stats.get("viewCount", 0) or 0),
                transcript=None,
                comments=comments,
                source="youtube_api_v3",
                tags=snippet.get("tags", []),
            )
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            detail = exc.response.text[:250] if exc.response is not None else ""
            if not allow_fixture_fallback:
                raise LiveIngestionError(f"YouTube API HTTP {status}: {detail}") from exc
            logger.warning("YouTube API HTTP %s; falling back to fixture", status)
            return self._fallback_from_fixture(video_id)
        except (requests.RequestException, KeyError, ValueError) as exc:
            if not allow_fixture_fallback:
                raise LiveIngestionError(f"YouTube API error: {exc}") from exc
            logger.warning("YouTube API failure (%s); falling back to fixture", exc)
            return self._fallback_from_fixture(video_id)

    def _get_video_metadata(self, video_id: str) -> dict:
        resp = requests.get(
            f"{YOUTUBE_API_BASE}/videos",
            params={"part": "snippet,statistics", "id": video_id, "key": self.api_key},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        if not items:
            raise ValueError(f"Video {video_id} not found or private/unavailable.")
        return items[0]

    def _get_top_comments(self, video_id: str, max_results: int = 10) -> List[CommentRecord]:
        try:
            resp = requests.get(
                f"{YOUTUBE_API_BASE}/commentThreads",
                params={
                    "part": "snippet",
                    "videoId": video_id,
                    "maxResults": max_results,
                    "order": "relevance",
                    "textFormat": "plainText",
                    "key": self.api_key,
                },
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.info("Comments unavailable for %s (%s)", video_id, exc)
            return []

        records: List[CommentRecord] = []
        for item in resp.json().get("items", []):
            top = item.get("snippet", {}).get("topLevelComment", {})
            snip = top.get("snippet", {})
            records.append(
                CommentRecord(
                    comment_id=top.get("id", ""),
                    author=snip.get("authorDisplayName", "anonymous"),
                    text=snip.get("textDisplay", ""),
                    like_count=int(snip.get("likeCount", 0) or 0),
                    published_at=snip.get("publishedAt"),
                )
            )
        return records

    def _fallback_from_fixture(self, video_id: str) -> VideoItem:
        items = load_fixture(self.fixture_path)
        for item in items:
            if item.video_id == video_id:
                return item
        return items[0]