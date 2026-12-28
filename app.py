from __future__ import annotations

import logging
import os
import uuid
from typing import List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.db import TriageDB
from src.exporter import export_escalations_csv, export_escalations_json
from src.models import PolicyCategory
from src.triage_engine import TriageEngine
from src.youtube_ingest import LiveIngestionError, YouTubeIngestor, load_fixture

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title="YouTube Policy Triage | Trust & Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 14px 18px;
    }
    .status-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .pill-live { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid #059669; }
    .pill-warn { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid #d97706; }
    .pill-risk { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid #dc2626; }
    .pill-safe { background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid #2563eb; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_db() -> TriageDB:
    return TriageDB()


db = get_db()
engine = TriageEngine()
ingestor = YouTubeIngestor()

yt_live = bool(os.getenv("YOUTUBE_API_KEY", "").strip())
gemini_live = bool(os.getenv("GEMINI_API_KEY", "").strip())

st.title("🛡️ YouTube Policy Triage")
st.markdown(
    f"""
    <span class="status-pill {'pill-live' if yt_live else 'pill-warn'}">
        YouTube API: {'LIVE' if yt_live else 'MISSING KEY'}
    </span>
    <span class="status-pill {'pill-live' if gemini_live else 'pill-warn'}">
        Classifier: {engine.model_name if gemini_live else 'RULE FALLBACK'}
    </span>
    <span class="status-pill pill-safe">
        Escalation Gate: confidence &lt; {engine.threshold:.2f}
    </span>
    """,
    unsafe_allow_html=True,
)
st.caption("Decision-support triage for Trust & Safety review. Outputs are **not** final enforcement actions.")

with st.sidebar:
    st.header("Live Analysis")
    url_input = st.text_input(
        "Paste YouTube URL or Video ID",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    if st.button("Analyze Live Video", type="primary", width='stretch', disabled=not url_input.strip()):
        with st.spinner("Fetching live YouTube metadata & comments..."):
            try:
                item = ingestor.fetch_video(url_input.strip(), allow_fixture_fallback=False)
                run_id = f"live-{uuid.uuid4().hex[:8]}"
                db.create_run(run_id=run_id, source=item.source, item_count=1)
                db.upsert_item(item)
                decision = engine.triage_item(item, run_id=run_id)
                db.save_decision(decision)
                if decision.model_version == "rule-fallback-v1":
                    st.warning("Gemini fallback used (`rule-fallback-v1`). Check GEMINI_API_KEY / model.")
                else:
                    st.success(f"Analyzed {item.video_id} ({decision.category.value}, {decision.confidence:.2f})")
                st.rerun()
            except (LiveIngestionError, ValueError) as exc:
                st.error(str(exc))

    st.divider()
    include_fixture = st.toggle("Include dummy fixture runs", value=False)
    st.subheader("Diagnostics")
    st.write(f"**YouTube Key:** {'✅ Loaded' if yt_live else '❌ Missing'}")
    st.write(f"**Gemini Key:** {'✅ Loaded' if gemini_live else '❌ Missing'}")
    st.write(f"**Model:** `{engine.model_name}`")

    with st.expander("Demo Fixture Controls"):
        if st.button("Load Sample Fixture Batch", width='stretch'):
            items = load_fixture()
            run_id = f"fixture-{uuid.uuid4().hex[:8]}"
            db.create_run(run_id=run_id, source="fixture", item_count=len(items))
            for item in items:
                db.upsert_item(item)
                decision = engine.triage_item(item, run_id=run_id)
                db.save_decision(decision)
            st.success(f"Loaded {len(items)} fixture items (toggle on to view).")
            st.rerun()
        if st.button("Purge Fixture Runs", width='stretch'):
            deleted = db.purge_fixture_runs()
            st.success(f"Removed {deleted} fixture run(s).")
            st.rerun()

rows = db.list_decisions(live_only=not include_fixture)
overrides = db.list_overrides(live_only=not include_fixture)

if not rows:
    st.info("No live analyses yet. Paste a public YouTube URL in the sidebar and click **Analyze Live Video**.")
    st.stop()

total_items = len(rows)
escalated_count = sum(1 for r in rows if r["needs_human_review"])
avg_conf = sum(r["confidence"] for r in rows) / total_items
live_gemini_count = sum(1 for r in rows if r["model_version"] != "rule-fallback-v1")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Analyzed", total_items)
k2.metric("Escalated (< 0.75)", escalated_count)
k3.metric("Avg Confidence", f"{avg_conf:.2f}")
k4.metric("Gemini Live Runs", live_gemini_count)
k5.metric("Human Overrides", len(overrides))

tab_queue, tab_analytics, tab_audit = st.tabs(
    ["📋 Triage Queue & Inspector", "📊 Live Analytics", "🧾 Audit Trail (Overrides)"]
)

with tab_queue:
    f1, f2, f3 = st.columns([2.5, 2, 1.2])
    categories = [c.value for c in PolicyCategory]
    selected_cats: List[str] = f1.multiselect("Category", options=categories, default=categories)
    conf_range = f2.slider("Confidence range", 0.0, 1.0, (0.0, 1.0), 0.01)
    only_escalated = f3.checkbox("Needs review only", value=False)

    filtered = [
        r
        for r in rows
        if r["category"] in selected_cats
        and conf_range[0] <= r["confidence"] <= conf_range[1]
        and (not only_escalated or r["needs_human_review"])
    ]

    if filtered:
        df = pd.DataFrame(
            [
                {
                    "decision_id": r["decision_id"],
                    "run_id": r["run_id"],
                    "source": r["source"],
                    "video_id": r["video_id"],
                    "title": r["title"],
                    "lang": r["language"],
                    "category": r["category"],
                    "confidence": r["confidence"],
                    "review": "ESCALATE" if r["needs_human_review"] else "OK",
                    "engine": r["model_version"],
                }
                for r in filtered
            ]
        )
        st.dataframe(
            df,
            width='stretch',
            hide_index=True,
            column_config={
                "confidence": st.column_config.ProgressColumn(
                    "confidence",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )
    else:
        st.warning("No records match the current filters.")

    e1, e2, _ = st.columns([1.3, 1.3, 4])
    e1.download_button(
        "Export Escalations CSV",
        data=export_escalations_csv(rows, include_fixture=include_fixture),
        file_name="escalation_queue.csv",
        mime="text/csv",
        width='stretch',
    )
    e2.download_button(
        "Export Escalations JSON",
        data=export_escalations_json(rows, include_fixture=include_fixture),
        file_name="escalation_queue.json",
        mime="application/json",
        width='stretch',
    )

    st.divider()
    st.subheader("Rationale Inspector & Human Override")
    if filtered:
        option_map = {
            f"decision_id={r['decision_id']} | run_id={r['run_id']} | {r['video_id']} | {r['category']} ({r['confidence']:.2f})": r
            for r in filtered
        }
        chosen_label = st.selectbox("Select decision to inspect", list(option_map.keys()))
        rec = option_map[chosen_label]

        c_left, c_right = st.columns([3, 2])
        with c_left:
            pill_cls = "pill-safe" if rec["category"] == "Safe" else "pill-risk"
            st.markdown(
                f"""
                <span class="status-pill {pill_cls}">{rec['category']}</span>
                <span class="status-pill pill-safe">Confidence: {rec['confidence']:.2f}</span>
                <span class="status-pill pill-warn">{rec['model_version']}</span>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"#### {rec['title']}")
            st.caption(f"`decision_id={rec['decision_id']}` · `run_id={rec['run_id']}` · `source={rec['source']}`")
            st.markdown(f"**Channel:** `{rec['channel_title']}` · **Language:** `{rec['language']}` · [Open on YouTube]({rec['url']})")
            st.progress(float(rec["confidence"]), text=f"Model Confidence: {rec['confidence']:.0%}")
            st.markdown(f"**AI Rationale:** {rec['rationale']}")
            st.markdown(f"**Policy Signals:** `{', '.join(rec['policy_signals']) or 'none'}`")
            if rec["escalation_reason"]:
                st.warning(f"Escalation Trigger: {rec['escalation_reason']}")
            with st.expander("Transcript & Top Public Comments"):
                st.text(rec["transcript"] or "No transcript available (metadata + comments analyzed).")
                for comment in rec["comments"][:8]:
                    st.caption(
                        f"**@{comment.get('author', 'anon')}** ({comment.get('like_count', 0)} likes): {comment.get('text', '')}"
                    )

        with c_right:
            with st.form(key=f"override_form_{rec['decision_id']}"):
                st.markdown("**Submit Human Override**")
                reviewer = st.text_input("Reviewer ID", value="analyst_01")
                new_cat = st.selectbox(
                    "Override Category",
                    options=[c.value for c in PolicyCategory],
                    index=[c.value for c in PolicyCategory].index(rec["category"]),
                )
                notes = st.text_area("Review Notes", placeholder="Required: explain rationale for override.")
                submitted = st.form_submit_button("Save Override", type="primary", width='stretch')
                if submitted:
                    try:
                        db.save_human_override(
                            decision_id=rec["decision_id"],
                            video_id=rec["video_id"],
                            reviewer=reviewer,
                            original_category=rec["category"],
                            override_category=PolicyCategory(new_cat),
                            notes=notes,
                        )
                        st.success("Override saved in audit trail.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

with tab_analytics:
    st.subheader("Live Distribution & Model Health")
    all_df = pd.DataFrame(rows)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("**Category Breakdown**")
        st.bar_chart(all_df["category"].value_counts())
    with ch2:
        st.markdown("**Confidence by Decision**")
        st.bar_chart(all_df[["video_id", "confidence"]].set_index("video_id"))

    st.markdown("**Engine Usage Breakdown**")
    st.dataframe(
        all_df["model_version"].value_counts().rename_axis("Engine").reset_index(name="Count"),
        width='stretch',
        hide_index=True,
    )

with tab_audit:
    st.subheader("Human Override Audit Trail")
    if not overrides:
        st.info("No human overrides recorded yet.")
    else:
        st.dataframe(pd.DataFrame(overrides), width='stretch', hide_index=True)