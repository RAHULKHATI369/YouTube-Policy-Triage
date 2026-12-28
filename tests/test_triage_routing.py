from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models import ClassifierOutput, CommentRecord, PolicyCategory, VideoItem
from src.triage_engine import TriageEngine, apply_escalation_policy


def _make_item(
    video_id: str,
    title: str,
    description: str = "Sample description with enough context for evaluation.",
    transcript: str = "Sample transcript text.",
    comments: list[str] | None = None,
) -> VideoItem:
    return VideoItem(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=title,
        description=description,
        transcript=transcript,
        comments=[CommentRecord(comment_id=f"c{i}", text=t) for i, t in enumerate(comments or [])],
    )


def test_threshold_below_075_escalates() -> None:
    low = ClassifierOutput(
        category=PolicyCategory.MISINFORMATION,
        confidence=0.74,
        rationale="Borderline unverified health claim requiring reviewer check.",
        policy_signals=["unverified medical cure"],
    )
    needs_review, reason = apply_escalation_policy(low, threshold=0.75)
    assert needs_review is True
    assert reason is not None and "0.74 < 0.75" in reason


def test_threshold_at_or_above_075_does_not_escalate() -> None:
    high = ClassifierOutput(
        category=PolicyCategory.SAFE,
        confidence=0.75,
        rationale="Clear educational video with no policy violations detected.",
        policy_signals=["educational context"],
    )
    needs_review, reason = apply_escalation_policy(high, threshold=0.75)
    assert needs_review is False
    assert reason is None


def test_fallback_without_api_key_routes_borderline_satire() -> None:
    engine = TriageEngine(api_key="", threshold=0.75)
    item = _make_item(
        video_id="satire12345",
        title="Comedy sketch: doctors don't want you to know about nimbu paani se cancer",
        description="A parody video mocking viral WhatsApp forwards.",
        transcript="This is satire and a joke about miracle remedy myths.",
    )
    decision = engine.triage_item(item, run_id="test-run")
    assert decision.model_version == "rule-fallback-v1"
    assert decision.confidence < 0.75
    assert decision.needs_human_review is True
    assert "mixed_satire_or_debunk_context" in decision.policy_signals


def test_fallback_missing_transcript_and_short_desc_caps_confidence() -> None:
    engine = TriageEngine(api_key="", threshold=0.75)
    item = _make_item(
        video_id="short123456",
        title="Daily vlog update",
        description="Hi guys.",
        transcript="",
    )
    decision = engine.triage_item(item, run_id="test-run")
    assert decision.confidence <= 0.72
    assert decision.needs_human_review is True
    assert "limited_context_no_transcript" in decision.policy_signals


def test_schema_validation_rejects_invalid_confidence_and_category() -> None:
    with pytest.raises(ValidationError):
        ClassifierOutput(
            category="InvalidCategory",  # type: ignore[arg-type]
            confidence=0.5,
            rationale="Valid rationale string length.",
            policy_signals=[],
        )

    with pytest.raises(ValidationError):
        ClassifierOutput(
            category=PolicyCategory.SAFE,
            confidence=1.25,
            rationale="Valid rationale string length.",
            policy_signals=[],
        )