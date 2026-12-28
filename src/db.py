from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    desc,
    insert,
    select,
)
from sqlalchemy.engine import Engine

from src.models import PolicyCategory, TriageDecision, VideoItem

logger = logging.getLogger(__name__)

DEFAULT_DB_URL = "sqlite:///triage.db"
metadata = MetaData()

runs_table = Table(
    "runs",
    metadata,
    Column("run_id", String(64), primary_key=True),
    Column("source", String(64), nullable=False),
    Column("item_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

items_table = Table(
    "items",
    metadata,
    Column("video_id", String(32), primary_key=True),
    Column("url", String(512), nullable=False),
    Column("title", Text, nullable=False),
    Column("description", Text, nullable=False, default=""),
    Column("channel_title", String(255), nullable=False, default="unknown"),
    Column("language", String(32), nullable=False, default="unknown"),
    Column("view_count", Integer, nullable=False, default=0),
    Column("transcript", Text, nullable=True),
    Column("comments_json", Text, nullable=False, default="[]"),
    Column("source", String(64), nullable=False, default="youtube_api_v3"),
    Column("ingested_at", DateTime(timezone=True), nullable=False),
)

decisions_table = Table(
    "decisions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), ForeignKey("runs.run_id"), nullable=False),
    Column("video_id", String(32), ForeignKey("items.video_id"), nullable=False),
    Column("category", String(64), nullable=False),
    Column("confidence", Float, nullable=False),
    Column("rationale", Text, nullable=False),
    Column("policy_signals_json", Text, nullable=False, default="[]"),
    Column("needs_human_review", Boolean, nullable=False, default=False),
    Column("escalation_reason", Text, nullable=True),
    Column("model_version", String(128), nullable=False),
    Column("rubric_version", String(32), nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False),
)

human_overrides_table = Table(
    "human_overrides",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("decision_id", Integer, ForeignKey("decisions.id"), nullable=False),
    Column("video_id", String(32), ForeignKey("items.video_id"), nullable=False),
    Column("reviewer", String(128), nullable=False),
    Column("original_category", String(64), nullable=False),
    Column("override_category", String(64), nullable=False),
    Column("notes", Text, nullable=False, default=""),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


class TriageDB:
    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", DEFAULT_DB_URL)
        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self.init_schema()

    def init_schema(self) -> None:
        metadata.create_all(self.engine)

    def create_run(self, run_id: str, source: str, item_count: int) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                insert(runs_table).values(
                    run_id=run_id,
                    source=source,
                    item_count=item_count,
                    created_at=datetime.now(timezone.utc),
                )
            )

    def upsert_item(self, item: VideoItem) -> None:
        comments_json = json.dumps([c.model_dump(mode="json") for c in item.comments])
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(items_table.c.video_id).where(items_table.c.video_id == item.video_id)
            ).first()
            if existing is None:
                conn.execute(
                    insert(items_table).values(
                        video_id=item.video_id,
                        url=item.url,
                        title=item.title,
                        description=item.description,
                        channel_title=item.channel_title,
                        language=item.language,
                        view_count=item.view_count,
                        transcript=item.transcript,
                        comments_json=comments_json,
                        source=item.source,
                        ingested_at=datetime.now(timezone.utc),
                    )
                )

    def save_decision(self, decision: TriageDecision) -> int:
        with self.engine.begin() as conn:
            res = conn.execute(
                insert(decisions_table).values(
                    run_id=decision.run_id,
                    video_id=decision.video_id,
                    category=decision.category.value,
                    confidence=decision.confidence,
                    rationale=decision.rationale,
                    policy_signals_json=json.dumps(decision.policy_signals),
                    needs_human_review=decision.needs_human_review,
                    escalation_reason=decision.escalation_reason,
                    model_version=decision.model_version,
                    rubric_version=decision.rubric_version,
                    decided_at=decision.decided_at,
                )
            )
            inserted_id = res.inserted_primary_key[0] if res.inserted_primary_key else None
            if inserted_id is None:
                raise RuntimeError("Failed to retrieve inserted decision ID.")
            return int(inserted_id)

    def save_human_override(
        self,
        decision_id: int,
        video_id: str,
        reviewer: str,
        original_category: str,
        override_category: PolicyCategory,
        notes: str,
    ) -> int:
        cleaned_notes = notes.strip()
        if not cleaned_notes:
            raise ValueError("Review notes are required before saving an override.")
        with self.engine.begin() as conn:
            res = conn.execute(
                insert(human_overrides_table).values(
                    decision_id=decision_id,
                    video_id=video_id,
                    reviewer=reviewer.strip() or "analyst_01",
                    original_category=original_category,
                    override_category=override_category.value,
                    notes=cleaned_notes,
                    created_at=datetime.now(timezone.utc),
                )
            )
            inserted_id = res.inserted_primary_key[0] if res.inserted_primary_key else None
            if inserted_id is None:
                raise RuntimeError("Failed to retrieve inserted override ID.")
            return int(inserted_id)

    def list_decisions(
        self,
        run_id: Optional[str] = None,
        live_only: bool = False,
    ) -> List[Dict[str, Any]]:
        stmt = (
            select(
                decisions_table.c.id.label("decision_id"),
                decisions_table.c.run_id,
                runs_table.c.source,
                decisions_table.c.video_id,
                items_table.c.url,
                items_table.c.title,
                items_table.c.channel_title,
                items_table.c.language,
                items_table.c.transcript,
                items_table.c.comments_json,
                decisions_table.c.category,
                decisions_table.c.confidence,
                decisions_table.c.rationale,
                decisions_table.c.policy_signals_json,
                decisions_table.c.needs_human_review,
                decisions_table.c.escalation_reason,
                decisions_table.c.model_version,
                decisions_table.c.rubric_version,
                decisions_table.c.decided_at,
            )
            .join(items_table, decisions_table.c.video_id == items_table.c.video_id)
            .join(runs_table, decisions_table.c.run_id == runs_table.c.run_id)
            .order_by(desc(decisions_table.c.decided_at), desc(decisions_table.c.id))
        )
        if run_id:
            stmt = stmt.where(decisions_table.c.run_id == run_id)
        if live_only:
            stmt = stmt.where(runs_table.c.source != "fixture")

        with self.engine.connect() as conn:
            rows = [dict(r._mapping) for r in conn.execute(stmt).all()]

        for row in rows:
            raw_signals = row.pop("policy_signals_json") or "[]"
            raw_comments = row.pop("comments_json") or "[]"
            try:
                row["policy_signals"] = json.loads(raw_signals)
            except json.JSONDecodeError:
                logger.warning("Invalid policy_signals_json for decision_id=%s", row.get("decision_id"))
                row["policy_signals"] = []
            try:
                row["comments"] = json.loads(raw_comments)
            except json.JSONDecodeError:
                logger.warning("Invalid comments_json for video_id=%s", row.get("video_id"))
                row["comments"] = []
        return rows

    def list_overrides(self, live_only: bool = False) -> List[Dict[str, Any]]:
        stmt = (
            select(
                human_overrides_table.c.id.label("override_id"),
                human_overrides_table.c.decision_id,
                decisions_table.c.run_id,
                runs_table.c.source,
                human_overrides_table.c.video_id,
                items_table.c.title,
                human_overrides_table.c.reviewer,
                human_overrides_table.c.original_category,
                human_overrides_table.c.override_category,
                human_overrides_table.c.notes,
                human_overrides_table.c.created_at,
            )
            .join(items_table, human_overrides_table.c.video_id == items_table.c.video_id)
            .join(decisions_table, human_overrides_table.c.decision_id == decisions_table.c.id)
            .join(runs_table, decisions_table.c.run_id == runs_table.c.run_id)
            .order_by(desc(human_overrides_table.c.created_at))
        )
        if live_only:
            stmt = stmt.where(runs_table.c.source != "fixture")

        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(stmt).all()]

    def purge_fixture_runs(self) -> int:
        with self.engine.begin() as conn:
            fixture_run_ids = [
                r[0]
                for r in conn.execute(
                    select(runs_table.c.run_id).where(runs_table.c.source == "fixture")
                ).all()
            ]
            if not fixture_run_ids:
                return 0

            decision_ids = [
                r[0]
                for r in conn.execute(
                    select(decisions_table.c.id).where(decisions_table.c.run_id.in_(fixture_run_ids))
                ).all()
            ]
            if decision_ids:
                conn.execute(
                    delete(human_overrides_table).where(
                        human_overrides_table.c.decision_id.in_(decision_ids)
                    )
                )
            conn.execute(
                delete(decisions_table).where(decisions_table.c.run_id.in_(fixture_run_ids))
            )
            res = conn.execute(delete(runs_table).where(runs_table.c.run_id.in_(fixture_run_ids)))
            return int(res.rowcount or 0)