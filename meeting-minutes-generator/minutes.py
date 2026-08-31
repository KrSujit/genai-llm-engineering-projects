"""
minutes.py
==========

Structuring layer for the Meeting Minutes & Action Item Generator.

Takes a raw meeting transcript (plain text, as produced by `transcribe.py`
or any Whisper-style transcription) and produces structured meeting minutes
in Markdown with the following sections:

    - Attendees
    - Summary
    - Decisions
    - Action Items (owner + due date, where mentioned)
    - Risks / Blockers

Two implementations are provided:

1. `generate_minutes_llm()` — closed-source LLM path. Uses the OpenAI
   Chat Completions API (model configurable, default "gpt-4o-mini") to read
   the transcript and produce the structured Markdown directly. This is the
   primary path and gives the best quality extraction, especially for
   loosely-worded decisions/action items buried in conversational text.

2. `generate_minutes_fallback()` — deterministic, dependency-free path used
   automatically when no OPENAI_API_KEY is configured (or the API call
   fails). It uses simple rule-based heuristics over the transcript text —
   speaker-turn parsing, keyword/phrase matching (e.g. "will", "I'll",
   "action:", "by <date>", names followed by task verbs) — to build a
   reasonably structured Markdown document without calling any LLM. This
   keeps the notebook fully runnable in environments with no API key/network
   access, which is exactly the environment this portfolio demo runs in.

`generate_minutes()` is the public entry point: it tries the LLM path first
(if a key is present) and transparently falls back to the heuristic path
otherwise, so calling code never has to branch on whether an API key exists.
"""

from __future__ import annotations

import os
import re
from datetime import datetime


SYSTEM_PROMPT = """You are an expert executive assistant who writes crisp, \
accurate meeting minutes for enterprise IT / SAP project status calls. \
Given a raw meeting transcript (with timestamps and speaker labels), \
produce structured meeting minutes in clean Markdown with exactly these \
sections, in this order:

## Attendees
## Summary
## Decisions
## Action Items
## Risks / Blockers

Rules:
- Attendees: list each speaker's name and role/team if stated in the transcript.
- Summary: 3-6 sentences, neutral tone, no invented facts.
- Decisions: bullet list of concrete decisions made during the meeting.
- Action Items: bullet list, each formatted as
  "**Owner** — task (Due: date or 'not specified')".
- Risks / Blockers: bullet list of risks, blockers, or open dependencies
  raised during the meeting.
- Do not fabricate names, dates, or facts that are not in the transcript.
- If a section has no content, write "- None noted." under it.
- Output ONLY the Markdown, no preamble or postscript.
"""


def generate_minutes(transcript: str, model: str = "gpt-4o-mini") -> str:
    """
    Public entry point. Produces structured Markdown minutes from a raw
    transcript, using the OpenAI LLM path when an API key is available and
    falling back to the deterministic heuristic extractor otherwise.

    Parameters
    ----------
    transcript : str
        Raw meeting transcript text (speaker-labeled, as Whisper-style
        transcripts in this project are formatted).
    model : str
        Chat model to use for the LLM path (default "gpt-4o-mini").

    Returns
    -------
    str
        Structured meeting minutes as a Markdown string.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        try:
            return generate_minutes_llm(transcript, model=model, api_key=api_key)
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any
            # failure of the network/API path should gracefully degrade to
            # the offline fallback rather than crash the pipeline.
            print(
                f"[minutes.py] LLM structuring failed ({exc!r}); "
                "falling back to heuristic extractor."
            )
            return generate_minutes_fallback(transcript)
    else:
        print(
            "[minutes.py] No OPENAI_API_KEY found in environment; "
            "using deterministic heuristic fallback extractor."
        )
        return generate_minutes_fallback(transcript)


def generate_minutes_llm(transcript: str, model: str = "gpt-4o-mini", api_key: str | None = None) -> str:
    """
    Closed-source LLM path: uses the OpenAI Chat Completions API to turn
    the raw transcript into structured Markdown minutes in one call.
    """
    import openai

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot use the LLM structuring path.")

    client = openai.OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Transcript:\n\n{transcript}"},
        ],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Deterministic fallback (no LLM, no API key, no network required)
# ---------------------------------------------------------------------------
#
# The heuristics below are intentionally simple and transparent rather than
# clever, so the fallback path is easy to audit and reason about. It is a
# safety net for offline / no-API-key environments — not a replacement for
# the LLM path's language understanding.

_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:\d{1,2}:\d{2}(?::\d{2})?\s+)?([A-Z][a-zA-Z.'-]+(?:\s[A-Z][a-zA-Z.'-]+)?)\s*:\s*(.+)$"
)

_ACTION_PATTERNS = [
    re.compile(r"\bI'?ll\b", re.IGNORECASE),
    re.compile(r"\bI will\b", re.IGNORECASE),
    re.compile(r"\bwill\s+\w+", re.IGNORECASE),
    re.compile(r"\baction\s*:", re.IGNORECASE),
    re.compile(r"\bto do\b", re.IGNORECASE),
]

_RISK_KEYWORDS = re.compile(
    r"\b(risk|blocker|blocked|issue|delay|concern|unconfirmed|hasn'?t confirmed|"
    r"can'?t start|slip|open decision|dependency|dependent)\b",
    re.IGNORECASE,
)

_DECISION_KEYWORDS = re.compile(
    r"\b(decided|decision|approved|confirmed|locked in|agreed|go with)\b",
    re.IGNORECASE,
)

_DUE_DATE_RE = re.compile(
    r"\bby\s+((?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"today|tomorrow|end of day(?: tomorrow)?|"
    r"January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?)",
    re.IGNORECASE,
)


def _parse_speaker_turns(transcript: str) -> list[tuple[str, str]]:
    """Split a Whisper-style transcript into (speaker, utterance) turns."""
    turns = []
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _SPEAKER_LINE_RE.match(line)
        if match:
            speaker, utterance = match.group(1).strip(), match.group(2).strip()
            turns.append((speaker, utterance))
    return turns


def _extract_attendees(turns: list[tuple[str, str]]) -> list[str]:
    seen = []
    for speaker, _ in turns:
        if speaker not in seen:
            seen.append(speaker)
    return seen


def _extract_action_items(turns: list[tuple[str, str]]) -> list[str]:
    items = []
    for speaker, utterance in turns:
        for sentence in re.split(r"(?<=[.!?])\s+", utterance):
            if any(p.search(sentence) for p in _ACTION_PATTERNS):
                due_match = _DUE_DATE_RE.search(sentence)
                due = due_match.group(1) if due_match else "not specified"
                # Trim overly long sentences a bit for readability.
                task = sentence.strip()
                items.append(f"**{speaker}** — {task} (Due: {due})")
    return items


def _extract_decisions(turns: list[tuple[str, str]]) -> list[str]:
    decisions = []
    for speaker, utterance in turns:
        for sentence in re.split(r"(?<=[.!?])\s+", utterance):
            if _DECISION_KEYWORDS.search(sentence):
                decisions.append(sentence.strip())
    return decisions


def _extract_risks(turns: list[tuple[str, str]]) -> list[str]:
    risks = []
    for speaker, utterance in turns:
        for sentence in re.split(r"(?<=[.!?])\s+", utterance):
            if _RISK_KEYWORDS.search(sentence):
                risks.append(sentence.strip())
    return risks


def _build_summary(turns: list[tuple[str, str]], max_sentences: int = 5) -> str:
    """
    Very simple extractive summary: picks the longest sentences from the
    transcript as a crude proxy for "information-dense" content. This is a
    heuristic stand-in for real summarization and is clearly inferior to
    the LLM path — that's the point of the fallback being a safety net,
    not a feature.
    """
    all_sentences = []
    for _speaker, utterance in turns:
        for sentence in re.split(r"(?<=[.!?])\s+", utterance):
            sentence = sentence.strip()
            if len(sentence.split()) >= 8:
                all_sentences.append(sentence)

    ranked = sorted(all_sentences, key=lambda s: len(s), reverse=True)
    top = ranked[:max_sentences]
    # Restore rough chronological order among the selected sentences.
    top_in_order = [s for s in all_sentences if s in top][:max_sentences]
    return " ".join(top_in_order) if top_in_order else "No summary could be extracted."


def generate_minutes_fallback(transcript: str) -> str:
    """
    Deterministic, dependency-free extractor. Produces structured Markdown
    minutes using regex/keyword heuristics only — no LLM call. Used
    automatically by `generate_minutes()` when no OPENAI_API_KEY is set, and
    can also be called directly for a fully offline pipeline.
    """
    turns = _parse_speaker_turns(transcript)

    attendees = _extract_attendees(turns)
    summary = _build_summary(turns)
    decisions = _extract_decisions(turns)
    action_items = _extract_action_items(turns)
    risks = _extract_risks(turns)

    def bullets(items: list[str]) -> str:
        if not items:
            return "- None noted."
        return "\n".join(f"- {item}" for item in items)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    md = f"""## Attendees
{bullets(attendees)}

## Summary
{summary}

## Decisions
{bullets(decisions)}

## Action Items
{bullets(action_items)}

## Risks / Blockers
{bullets(risks)}

---
*Generated by the deterministic heuristic fallback extractor (no LLM used) on {generated_at}.*
"""
    return md
