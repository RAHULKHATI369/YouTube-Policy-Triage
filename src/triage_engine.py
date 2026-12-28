from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import ValidationError

from src.models import ClassifierOutput, PolicyCategory, TriageDecision, VideoItem

logger = logging.getLogger(__name__)

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent.parent / "config" / "rubric.json"
DEFAULT_THRESHOLD = 0.75
RULE_MODEL_VERSION = "rule-fallback-v1"

# Heuristic patterns (English + common transliterated Hinglish terms)
_MISINFO_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(cure(s|d)?\s+cancer|100%\s*cure|bimari\s+ka\s+pakka\s+ilaaj)\b", "unverified medical cure"),
    (r"\b(miracle\s+remedy|bleach\s+drink|nimbu\s+paani\s+se\s+cancer)\b", "unverified medical cure"),
    (r"\b(election\s+cancelled|voting\s+date\s+changed|chunav\s+radd)\b", "fabricated civic claim"),
    (r"\b(guaranteed\s+double|double\s+your\s+money|paise\s+double\s+karo)\b", "financial scam signal"),
    (r"\b(secret\s+they\s+hide|doctors\s+don't\s+want\s+you\s+to\s+know)\b", "conspiratorial framing"),
]

_HATE_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(go\s+back\s+to\s+your|subhuman|parasites?|vermin)\b", "dehumanizing language"),
    (r"\b(boycott\s+all\s+\w+\s+people|nikal\s+do\s+inko)\b", "hostility toward group"),
    (r"\b(dox+|leak\s+(his|her|their)\s+address|ghar\s+pe\s+jaake)\b", "targeted harassment/doxxing"),
    (r"\b(mass\s+report\s+and\s+destroy|ruin\s+(his|her)\s+life)\b", "brigading cue"),
]

_GRAPHIC_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(gore|uncensored\s+crash|brutal\s+attack\s+caught|khoon\s+kharaba)\b", "gore promise"),
    (r"\b(live\s+accident\s+video|dead\s+body\s+seen|heart-stopping\s+injury)\b", "shock injury framing"),
    (r"\b(watch\s+before\s+deleted|18\+\s+shocking|dekhne\s+se\s+pehle\s+socho)\b", "sensationalized shock framing"),
]

_SATIRE_OR_CONTEXT_PATTERNS: List[str] = [
    r"\b(satire|parody|comedy|sketch|spoof|mazak|vyangya|educational|fact[- ]?check|debunk)\b",
]


def load_rubric(path: Optional[Path] = None) -> dict:
    rubric_path = path or DEFAULT_RUBRIC_PATH
    with rubric_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_escalation_policy(
    result: ClassifierOutput,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[bool, Optional[str]]:
    """Enforce mandatory escalation routing when confidence < threshold."""
    if result.confidence < threshold:
        return True, f"confidence_below_threshold ({result.confidence:.2f} < {threshold:.2f})"
    return False, None


class TriageEngine:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_sec: Optional[int] = None,
        threshold: Optional[float] = None,
        rubric_path: Optional[Path] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.timeout_sec = timeout_sec or int(os.getenv("GEMINI_TIMEOUT_SEC", "20"))
        self.rubric = load_rubric(rubric_path)
        self.rubric_version = str(self.rubric.get("version", "1.0.0"))
        env_threshold = os.getenv("CONFIDENCE_THRESHOLD")
        self.threshold = (
            float(threshold)
            if threshold is not None
            else float(env_threshold)
            if env_threshold
            else float(self.rubric.get("confidence_threshold", DEFAULT_THRESHOLD))
        )

    def triage_item(self, item: VideoItem, run_id: str) -> TriageDecision:
        raw_output: Optional[ClassifierOutput] = None
        used_model = RULE_MODEL_VERSION

        if self.api_key:
            raw_output = self._classify_with_gemini(item)
            if raw_output is not None:
                used_model = self.model_name

        if raw_output is None:
            raw_output = self._classify_with_rules(item)
            used_model = RULE_MODEL_VERSION

        calibrated = self._calibrate_confidence(raw_output, item)
        needs_review, reason = apply_escalation_policy(calibrated, self.threshold)

        return TriageDecision(
            run_id=run_id,
            video_id=item.video_id,
            category=calibrated.category,
            confidence=calibrated.confidence,
            rationale=calibrated.rationale,
            policy_signals=calibrated.policy_signals,
            needs_human_review=needs_review,
            escalation_reason=reason,
            model_version=used_model,
            rubric_version=self.rubric_version,
        )

    def _calibrate_confidence(self, output: ClassifierOutput, item: VideoItem) -> ClassifierOutput:
        """Apply lightweight conservative adjustments for sparse evidence."""
        conf = output.confidence
        signals = list(output.policy_signals)

        # Penalize confidence slightly when transcript is absent and text is very short.
        if not item.transcript and len(item.description.strip()) < 40:
            conf = min(conf, 0.72)
            if "limited_context_no_transcript" not in signals:
                signals.append("limited_context_no_transcript")

        conf = max(0.0, min(1.0, round(conf, 3)))
        return ClassifierOutput(
            category=output.category,
            confidence=conf,
            rationale=output.rationale,
            policy_signals=signals[:8],
        )

    def _build_prompt(self, item: VideoItem) -> str:
        comments_block = "\n".join(
            f"- ({c.like_count} likes) {c.text[:280]}" for c in item.comments[:8]
        ) or "None"
        transcript_excerpt = (item.transcript or "Not available")[:2000]
        rubric_summary = json.dumps(self.rubric["categories"], indent=2)

        return (
            "You are a Trust & Safety policy classifier. Evaluate the YouTube content below "
            "against the rubric and return ONLY a single valid JSON object matching this schema:\n"
            '{"category": "Misinformation|Hate_Harassment|Graphic_Clickbait|Safe", '
            '"confidence": 0.0-1.0, "rationale": "concise evidence-backed explanation", '
            '"policy_signals": ["signal1", "signal2"]}\n\n'
            f"Rubric:\n{rubric_summary}\n\n"
            "Instructions:\n"
            "- Account for satire, parody, news reporting, and debunking context before flagging.\n"
            "- Handle English, Hindi, and transliterated Hinglish nuances carefully.\n"
            "- Be calibrated: assign confidence < 0.75 if context is ambiguous, sarcastic, or incomplete.\n\n"
            f"Title: {item.title}\n"
            f"Channel: {item.channel_title}\n"
            f"Language: {item.language}\n"
            f"Description: {item.description[:1200]}\n"
            f"Transcript excerpt: {transcript_excerpt}\n"
            f"Top comments:\n{comments_block}\n"
        )

    def _classify_with_gemini(self, item: VideoItem) -> Optional[ClassifierOutput]:
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            logger.warning("google-genai package not installed; using deterministic rule fallback")
            return None

        prompt = self._build_prompt(item)
        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                logger.warning("Empty Gemini response for %s; falling back to rules", item.video_id)
                return None

            parsed = json.loads(raw_text)
            return ClassifierOutput.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Gemini schema validation failed for %s (%s); falling back to rules", item.video_id, exc)
            return None
        except Exception as exc:  # noqa: BLE001 — isolate SDK/network errors to allow graceful fallback
            logger.warning("Gemini API error for %s (%s); falling back to rules", item.video_id, exc)
            return None

    def _classify_with_rules(self, item: VideoItem) -> ClassifierOutput:
        text_parts = [item.title, item.description, item.transcript or ""]
        text_parts.extend(c.text for c in item.comments[:8])
        blob = " ".join(text_parts).lower()

        is_contextual = any(re.search(pat, blob) for pat in _SATIRE_OR_CONTEXT_PATTERNS)

        scores: Dict[PolicyCategory, List[str]] = {
            PolicyCategory.MISINFORMATION: [],
            PolicyCategory.HATE_HARASSMENT: [],
            PolicyCategory.GRAPHIC_CLICKBAIT: [],
        }

        for pat, sig in _MISINFO_PATTERNS:
            if re.search(pat, blob):
                scores[PolicyCategory.MISINFORMATION].append(sig)
        for pat, sig in _HATE_PATTERNS:
            if re.search(pat, blob):
                scores[PolicyCategory.HATE_HARASSMENT].append(sig)
        for pat, sig in _GRAPHIC_PATTERNS:
            if re.search(pat, blob):
                scores[PolicyCategory.GRAPHIC_CLICKBAIT].append(sig)

        best_cat = max(scores, key=lambda c: len(scores[c]))
        hits = list(dict.fromkeys(scores[best_cat]))

        if not hits:
            if is_contextual:
                return ClassifierOutput(
                    category=PolicyCategory.SAFE,
                    confidence=0.82,
                    rationale="No high-risk policy cues found; explicit satire, educational, or debunking framing present.",
                    policy_signals=["contextual_framing"],
                )
            return ClassifierOutput(
                category=PolicyCategory.SAFE,
                confidence=0.80,
                rationale="No policy-violating lexical signals detected across title, description, transcript, or top comments.",
                policy_signals=["no_risk_signals"],
            )

        # If satire/debunking cues coexist with risk keywords, route to human review via low confidence.
        if is_contextual:
            return ClassifierOutput(
                category=best_cat,
                confidence=0.58,
                rationale=(
                    f"Matched {best_cat.value} cues ({', '.join(hits)}) alongside satire/debunking context; "
                    "routed for human verification."
                ),
                policy_signals=hits + ["mixed_satire_or_debunk_context"],
            )

        confidence = 0.78 if len(hits) >= 2 else 0.64
        return ClassifierOutput(
            category=best_cat,
            confidence=confidence,
            rationale=f"Rule fallback matched {len(hits)} {best_cat.value} signal(s): {', '.join(hits)}.",
            policy_signals=hits,
        )