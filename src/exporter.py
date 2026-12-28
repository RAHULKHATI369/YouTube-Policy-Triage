from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List

ESCALATION_COLUMNS = [
    "decision_id",
    "run_id",
    "source",
    "video_id",
    "url",
    "title",
    "channel_title",
    "language",
    "category",
    "confidence",
    "escalation_reason",
    "policy_signals",
    "rationale",
    "model_version",
    "decided_at",
]


def filter_escalation_queue(rows: List[Dict[str, Any]], include_fixture: bool = False) -> List[Dict[str, Any]]:
    return [
        r
        for r in rows
        if bool(r.get("needs_human_review"))
        and (include_fixture or r.get("source") != "fixture")
    ]


def export_escalations_csv(rows: List[Dict[str, Any]], include_fixture: bool = False) -> str:
    queue = filter_escalation_queue(rows, include_fixture=include_fixture)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=ESCALATION_COLUMNS)
    writer.writeheader()
    for row in queue:
        writer.writerow(
            {
                "decision_id": row.get("decision_id"),
                "run_id": row.get("run_id"),
                "source": row.get("source", "youtube_api_v3"),
                "video_id": row.get("video_id"),
                "url": row.get("url"),
                "title": row.get("title"),
                "channel_title": row.get("channel_title"),
                "language": row.get("language"),
                "category": row.get("category"),
                "confidence": row.get("confidence"),
                "escalation_reason": row.get("escalation_reason") or "",
                "policy_signals": "; ".join(row.get("policy_signals") or []),
                "rationale": row.get("rationale"),
                "model_version": row.get("model_version"),
                "decided_at": str(row.get("decided_at")),
            }
        )
    return buf.getvalue()


def export_escalations_json(rows: List[Dict[str, Any]], include_fixture: bool = False) -> str:
    queue = filter_escalation_queue(rows, include_fixture=include_fixture)
    serializable = [
        {
            col: (str(row.get(col)) if col == "decided_at" else row.get(col))
            for col in ESCALATION_COLUMNS
        }
        for row in queue
    ]
    return json.dumps(serializable, indent=2, ensure_ascii=False)