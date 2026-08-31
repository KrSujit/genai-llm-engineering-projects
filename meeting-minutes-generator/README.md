# Meeting Minutes & Action Item Generator

Converts meeting audio into structured, shareable meeting minutes —
Attendees, Summary, Decisions, Action Items (owner + due date), and
Risks/Blockers — using a two-stage pipeline that deliberately mixes
open-source and closed-source models.

Built as a portfolio project by a former SAP solutions architect
transitioning into GenAI/LLM engineering; the sample scenario is an SAP
S/4HANA migration project status call, a meeting format the author has sat
through many times in real SAP delivery engagements.

## Overview

Enterprise project teams (SAP delivery teams especially) run a lot of
recurring status calls, and someone always ends up manually writing up
minutes and chasing action items afterward. This project automates that:
point it at a recording of a meeting and it returns clean, structured
Markdown minutes ready to paste into Confluence, SharePoint, or an email.

The pipeline has two independent stages so each can be swapped/upgraded
without touching the other:

1. **Transcription** — audio to text (Whisper, hosted or local)
2. **Structuring** — text to structured Markdown minutes (LLM, or a
   deterministic offline fallback)

## Architecture

```
                 ┌─────────────────────┐
   audio file    │   Stage 1:          │   raw transcript
  (.wav/.mp3/    │   Transcription     │   (speaker-labeled,
   .m4a)   ─────▶│   (transcribe.py)   │──▶ timestamped text)
                 └─────────────────────┘
                   ▲                ▲
        closed-source            open-source
        OpenAI Whisper API       local openai-whisper /
        (whisper-1 model)        faster-whisper package


                 ┌─────────────────────┐
  raw transcript │   Stage 2:          │   structured minutes
       ─────────▶│   Structuring       │──▶ (Markdown: Attendees,
                 │   (minutes.py)      │    Summary, Decisions,
                 └─────────────────────┘    Action Items, Risks)
                   ▲                ▲
        closed-source            open-source / offline
        OpenAI Chat Completions  deterministic heuristic
        (gpt-4o-mini)            extractor (regex/keywords,
                                 no LLM, no network)
```

Each stage independently picks a closed-source (hosted API) or
open-source/offline implementation:

| Stage | Closed-source path | Open-source / offline path |
|---|---|---|
| Transcription | OpenAI Whisper API (`whisper-1`) | Local Whisper via `openai-whisper` or `faster-whisper` |
| Structuring | OpenAI Chat Completions (`gpt-4o-mini`) | Deterministic regex/keyword heuristic extractor |

**Why mix both?** A single-vendor pipeline is easy to build but brittle in
practice. Real engagements — SAP projects especially, where recordings can
contain client-confidential commercial and technical detail — often need
audio to stay on-premises or in a private cloud, which rules out a hosted
transcription API for some meetings but not others. Cost also varies: a
hosted API is simplest for occasional use, but a local model amortizes
better at high call volume. This project's structuring stage additionally
demonstrates graceful degradation: it works with zero external
dependencies (no API key, no network) via the heuristic fallback, and
automatically upgrades to LLM-quality structuring the moment an API key is
available — so the same code runs in a fully offline demo environment and
in a production deployment with only a config change.

## Tech Stack

- **Python 3.11**
- **OpenAI Python SDK** (`openai`) — Whisper transcription API +
  Chat Completions for structuring
- **openai-whisper** / **faster-whisper** (optional, documented, not
  required to run the notebook) — local/open-source Whisper backends
- **Jupyter / nbconvert** — executable notebook demo
- Standard library `re`, `dataclasses`-style plain functions for the
  deterministic fallback extractor — no heavy NLP dependencies

## Setup

```bash
cd meeting-minutes-generator
pip install -r requirements.txt

# Optional, only needed for the LLM structuring path:
export OPENAI_API_KEY=sk-...

# Optional, only needed to run transcribe() against local Whisper models:
# pip install openai-whisper      # or: pip install faster-whisper
```

Without `OPENAI_API_KEY` set, everything still runs — `minutes.py`
automatically uses the deterministic heuristic fallback for the
structuring stage, and `notebook.ipynb` runs end-to-end using the
pre-written sample transcript (no audio, no network required at all).

## Usage

### Run the notebook demo (no audio file, no API key needed)

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

This loads `sample_transcript.txt` directly (skipping Stage 1) and runs
Stage 2 structuring, displaying the final Markdown minutes inline.

### Point `transcribe()` at a real audio file

```python
from transcribe import transcribe
from minutes import generate_minutes

# Stage 1 — closed-source hosted Whisper (requires OPENAI_API_KEY):
transcript = transcribe("recordings/status_call.m4a", backend="openai_api")

# ...or Stage 1 — open-source, fully local:
# transcript = transcribe("recordings/status_call.m4a", backend="faster_whisper", model_size="base")

# Stage 2 — structure the transcript into Markdown minutes:
markdown_minutes = generate_minutes(transcript)
print(markdown_minutes)
```

### Run the fallback extractor directly (skip the LLM path on purpose)

```python
from minutes import generate_minutes_fallback

markdown_minutes = generate_minutes_fallback(transcript)
```

## Example Walkthrough

Input: `sample_transcript.txt` — a fictional ~7-minute weekly status call
for an SAP S/4HANA migration project ("Solvara Manufacturing"), with 4
speakers discussing Basis/infra issues, an FI-CO configuration decision, a
confirmed go-live date, cutover planning, an EDI vendor risk, and training
progress.

Output produced by `generate_minutes()` (deterministic fallback path,
since this repo runs with no `OPENAI_API_KEY` configured — the exact
output baked into `notebook.ipynb`):

> ## Attendees
> - Priya Nair
> - Tom Baynes
> - Daniel Kessler
> - Rachel Ofori
>
> ## Summary
> On the call we have myself as project lead, Tom Baynes from Basis, Rachel
> Ofori from Functional/FI-CO, and Daniel Kessler from the client side
> representing Solvara IT. We did hit an issue with the HANA DB sizing on
> the new QAS instance, it's running about 15 percent over the allocated
> memory footprint during the batch window. There's one open decision
> though — the client hasn't confirmed whether they want parallel
> valuation ledgers for the two local GAAP requirements in Germany and
> Poland. One more risk I want to flag — we're relying on a third-party
> EDI middleware vendor for the order-to-cash interfaces, and they haven't
> confirmed their test environment availability yet. Action items: Tom to
> propose HANA sizing fix by Thursday, Daniel to escalate the infra ticket
> today, Tom to finalize authorization roles for Rachel by next Wednesday,
> Tom to draft the cutover runbook by September 15th, I will draft the
> business cutover checklist by September 20th, Daniel to chase the EDI
> vendor and report back by Friday, and Rachel to complete the FI-CO
> training draft by September 5th.
>
> ## Decisions
> - We discussed this internally and the business has decided to go with
>   parallel ledgers for both entities.
> - Great, that's a decision worth capturing — parallel valuation ledgers
>   approved for Germany and Poland.
> - Yes, the steering committee confirmed the go-live weekend of October
>   17th through 19th.
> - *(plus additional matched sentences — see notebook for the full list)*
>
> ## Action Items
> - **Tom Baynes** — I'll raise a ticket with the infra team today and I
>   will have a resizing proposal ready by Thursday. (Due: Thursday)
> - **Daniel Kessler** — I'll send the formal sign-off email by end of day
>   tomorrow. (Due: end of day tomorrow)
> - **Rachel Ofori** — I'll update the ledger configuration this week and
>   have it ready for review by next Monday. (Due: next Monday)
> - **Tom Baynes** — I'll get the authorization roles finalized and sent
>   to Rachel by next Wednesday. (Due: next Wednesday)
> - **Tom Baynes** — I'll draft the technical cutover runbook and share it
>   with the team for review by September 15th. (Due: September 15th)
> - **Priya Nair** — I'll have a first draft [of the business cutover
>   checklist] by September 20th. (Due: September 20th)
> - **Daniel Kessler** — I'll follow up today and report back by Friday.
>   (Due: Friday)
> - **Rachel Ofori** — I will complete the first full draft by September
>   5th and share it with Daniel for business review. (Due: September 5th)
>
> ## Risks / Blockers
> - HANA DB sizing on the new QAS instance is running ~15% over the
>   allocated memory footprint during the batch window; blocks the start
>   of performance testing (est. 2-3 day delay).
> - Parallel valuation ledger decision was initially an open item blocking
>   FI-CO config (resolved during the call — see Decisions).
> - Third-party EDI middleware vendor has not confirmed test environment
>   availability; a slip would delay the integration testing cycle.

*(Truncated/tidied for README readability — the full, untruncated raw
output of both the heuristic extractor and, when an API key is present,
the LLM path is baked into the executed `notebook.ipynb`.)*

Note how the heuristic fallback is intentionally more verbose and noisier
than an LLM would be (e.g. it occasionally pulls in a rhetorical question
as a "decision" candidate) — that's expected and documented behavior for a
regex-based safety net, not a bug. Set `OPENAI_API_KEY` and re-run to see
the tighter, LLM-structured version instead.

## Limitations & Future Work

- **Heuristic fallback is intentionally crude.** It over-recalls on
  Decisions/Risks (keyword matches include rhetorical questions and
  restated context, not just true decisions) and its "Summary" is a
  crude extractive stand-in (longest sentences), not real abstraction. It
  exists as an offline safety net, not a quality target.
- **No diarization confidence / speaker-attribution guarantees.** The
  sample transcript hand-labels speakers; a production pipeline would need
  Whisper diarization (e.g. via `pyannote.audio`) or a diarizing API, since
  vanilla Whisper does not label speakers on its own.
- **Due-date extraction is string-based, not calendar-aware.** "next
  Wednesday" or "by Friday" are captured verbatim rather than resolved to
  an absolute date relative to the meeting date.
- **Single LLM call per meeting.** Very long meetings (over the model's
  context window) would need chunking + a map-reduce style summarization
  strategy.
- **No persistence/integration layer yet.** Natural next step: push
  generated minutes to Confluence/SharePoint/Slack/email automatically,
  and open action items directly as Jira/ADO tickets with the
  extracted owner and due date.
- **No automated evaluation harness.** Future work: a small labeled set of
  transcripts with gold-standard minutes, scored with an LLM-as-judge or
  ROUGE-style overlap metric, to regression-test prompt/heuristic changes.
- **Local Whisper backends are documented but not benchmarked here** (no
  audio asset in this repo) — a follow-up would compare
  `openai-whisper` vs `faster-whisper` latency/accuracy on real recordings
  of varying audio quality (e.g. noisy conference-room mics).
