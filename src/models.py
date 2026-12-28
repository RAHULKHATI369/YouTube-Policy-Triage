from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PolicyCategory(str, Enum):
    MISINFORMATION = "Misinformation"
    HATE_HARASSMENT = "Hate_Harassment"
    GRAPHIC_CLICKBAIT = "Graphic_Clickbait"
    SAFE = "Safe"


class CommentRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    comment_id: str
    author: str = "anonymous"
    text: str
    like_count: int = Field(default=0, ge=0)
    published_at: Optional[datetime] = None


class VideoItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    video_id: str = Field(..., min_length=1)
    url: str
    title: str
    description: str = ""
    channel_title: str = "unknown"
    language: str = "unknown"
    published_at: Optional[datetime] = None
    view_count: int = Field(default=0, ge=0)
    transcript: Optional[str] = None
    comments: List[CommentRecord] = Field(default_factory=list)
    source: str = "fixture"
    tags: List[str] = Field(default_factory=list)


class ClassifierOutput(BaseModel):
    """Strict schema expected from Gemini or deterministic fallback."""

    model_config = ConfigDict(extra="forbid")

    category: PolicyCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=10, max_length=1000)
    policy_signals: List[str] = Field(default_factory=list)

    @field_validator("policy_signals")
    @classmethod
    def clean_signals(cls, v: List[str]) -> List[str]:
        return [s.strip() for s in v if s and s.strip()][:8]


class TriageDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str
    video_id: str
    category: PolicyCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str
    policy_signals: List[str] = Field(default_factory=list)
    needs_human_review: bool
    escalation_reason: Optional[str] = None
    model_version: str
    rubric_version: str
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EscalationRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str
    video_id: str
    url: str
    title: str
    channel_title: str
    language: str
    category: PolicyCategory
    confidence: float
    escalation_reason: str
    rationale: str
    policy_signals: List[str]
    model_version: str
    decided_at: datetime