# Multi-Modal Airline Customer Support Agent

A conversational customer-support agent for a fictional airline, with a chat
UI and LLM function-calling wired to real (mock) backend workflows: flight
status lookups, ticket price quotes, and baggage allowance checks.

## Overview

Airline support chatbots are a canonical real-world use case for LLM
function-calling: the model doesn't need to *know* prices, gates, or delays —
it needs to recognize intent, call the right tool with the right arguments,
and turn structured tool output into a clear, on-brand answer. This project
implements that pattern end-to-end:

- A small mock airline backend (route pricing table + seeded flight-status
  records + baggage-allowance rules).
- Three callable tools (`get_ticket_price`, `get_flight_status`,
  `check_baggage_allowance`) exposed to the model via the OpenAI Python SDK's
  function-calling API.
- An agent loop that sends the conversation + tool schemas to the model,
  executes whichever tool(s) it requests, feeds the results back, and returns
  the model's final natural-language answer.
- A **fully offline fallback**: a deterministic regex/keyword intent parser
  that reproduces the same three tool-backed behaviors with no API key at
  all, so the project is always demonstrable.
- A Gradio `ChatInterface` UI wired directly to the same `chat()` function
  used in both modes.

## Architecture

```
                     ┌───────────────────────────┐
                     │      app.py (Gradio UI)    │
                     │  gr.ChatInterface(chat)    │
                     └─────────────┬──────────────┘
                                   │  message, history
                                   ▼
                     ┌───────────────────────────┐
                     │   agent.py :: chat(...)    │
                     │  OPENAI_API_KEY set?       │
                     └───────┬───────────┬───────┘
                     yes │           │ no
                          ▼           ▼
        ┌──────────────────────┐   ┌───────────────────────────┐
        │ _run_openai_agent()  │   │ _fallback_agent()          │
        │ OpenAI function-     │   │ regex/keyword intent       │
        │ calling loop         │   │ parser (offline, no key)   │
        └──────────┬───────────┘   └──────────────┬─────────────┘
                    │                              │
                    └──────────────┬───────────────┘
                                   ▼
                 ┌─────────────────────────────────────┐
                 │  Tools: get_ticket_price,            │
                 │  get_flight_status,                  │
                 │  check_baggage_allowance             │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │  Mock backend: TICKET_PRICES,        │
                 │  FLIGHT_STATUS, BAGGAGE_ALLOWANCE    │
                 │  (in-memory dicts, agent.py)         │
                 └─────────────────────────────────────┘
```

Both the live-LLM path and the offline-fallback path call the exact same
Python tool functions and read from the exact same mock backend, so answers
are consistent regardless of which mode is active — only *how the intent is
recognized and phrased* differs.

## Tech Stack

- **Python 3.10+**
- **OpenAI Python SDK** (`openai`) — Chat Completions API with function
  (tool) calling, model configurable via `OPENAI_MODEL` (default
  `gpt-4o-mini`)
- **Gradio** (`gradio.ChatInterface`) — lightweight local chat UI
- **Jupyter / nbconvert** — the demo notebook
- No external database — the backend is in-memory Python dicts, intentionally
  kept simple and inspectable for a portfolio project

## Setup

```bash
cd multimodal-airline-support-agent
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt

# Optional — enables the live LLM function-calling agent.
# Without this, the agent automatically uses the offline fallback parser.
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini   # optional, this is the default
```

## Usage

**Interactive chat UI (local only):**

```bash
python app.py
```

Opens a Gradio chat window (typically `http://127.0.0.1:7860`) with example
prompts pre-loaded. Works with or without `OPENAI_API_KEY` set.

**Programmatic / scripted use:**

```python
from agent import chat

history = []
reply = chat("What's the status of flight BA249?", history)
print(reply)
```

**Notebook walkthrough:**

Open [`notebook.ipynb`](./notebook.ipynb) for a narrated tour of the mock
backend, the three tools, and several example conversational turns run
directly against `chat()` (no web server, so it executes cleanly end-to-end
via `jupyter nbconvert --execute`). The notebook's outputs are pre-baked so
you can read it without re-running anything.

## Example Walkthrough

With no `OPENAI_API_KEY` set, the offline fallback parser handles:

| User message | Tool invoked | Response (abridged) |
|---|---|---|
| "What's the price of a ticket to Tokyo?" | `get_ticket_price("Tokyo")` | "A round-trip ticket to Tokyo starts at $1400." |
| "What's the status of flight BA249?" | `get_flight_status("BA249")` | "Flight BA249 (LONDON -> NEW YORK) is currently 'On Time'. Departure gate: A12." |
| "What's the baggage allowance for business class?" | `check_baggage_allowance("business")` | "Business fare allows 2 checked bag(s) up to 32kg each, plus carry-on: 2 bags + 1 personal item." |
| "Is flight AF178 delayed?" | `get_flight_status("AF178")` | "Flight AF178 (PARIS -> TOKYO) is currently 'Delayed', running 45 minutes late. Departure gate: B04." |

With `OPENAI_API_KEY` set, the same four messages are instead routed through
`_run_openai_agent()`: the model receives the `TOOLS_SCHEMA` definitions,
decides which function to call and with what arguments, and the agent loop
executes the real Python function, feeds the JSON result back to the model,
and returns its final natural-language reply — typically similar in content
but more conversational and context-aware (e.g. it can handle follow-ups like
"and what about first class instead?").

## Limitations & Future Work

- **Mock data only** — pricing, flight status, and baggage rules are static
  in-memory dictionaries (8 cities, 10 flights, 4 fare classes), not a real
  reservation system or live flight-data API.
- **Fallback parser is stateless** — each fallback message is classified
  independently with no conversational memory; the live LLM path does carry
  `history` and can resolve pronoun/follow-up references.
- **No booking-change or cancellation tool yet** — the brief calls for flight
  status, price lookup, and one more tool; baggage allowance was chosen as
  the third. A natural next step is a `change_booking(booking_ref, new_date)`
  tool with a mock reservations table.
- **No streaming** — responses are returned in full rather than token-streamed;
  Gradio's `ChatInterface` supports streaming generators, which would be a
  straightforward enhancement.
- **No automated tests** — the fallback parser and tool functions are simple
  enough to be manually verified (see the notebook), but a real project would
  add `pytest` coverage for intent classification edge cases and tool-argument
  validation.
- **Single-language, USD-only** — no localization or currency conversion.
