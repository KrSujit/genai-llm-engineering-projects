"""
agent.py
--------
Core logic for the Multi-Modal Airline Customer Support Agent.

Contains:
  - A mock airline backend (routes/prices, flight status, baggage rules)
  - Three function-calling "tools" the LLM can invoke
  - An agent loop built on the OpenAI Python SDK's function-calling API
  - A deterministic fallback intent parser used when no OPENAI_API_KEY is set
  - The `chat(message, history)` entry point consumed by the Gradio UI

This module is import-safe with no API key present: it never raises at
import time, and `chat()` transparently falls back to the rule-based
parser so the notebook and tests can run fully offline.
"""

import json
import os
import re

# ---------------------------------------------------------------------------
# 1. Mock airline backend
# ---------------------------------------------------------------------------

# Base round-trip ticket prices in USD, keyed by destination city (uppercase).
TICKET_PRICES = {
    "LONDON": 799,
    "PARIS": 899,
    "TOKYO": 1400,
    "BERLIN": 499,
    "NOIDA": 1200,
    "SYDNEY": 1900,
    "DUBAI": 950,
    "NEW YORK": 650,
}

# Seeded flight-status lookup, keyed by flight number (uppercase).
FLIGHT_STATUS = {
    "BA249": {"status": "On Time", "gate": "A12", "delay_minutes": 0, "route": "LONDON -> NEW YORK"},
    "AF178": {"status": "Delayed", "gate": "B04", "delay_minutes": 45, "route": "PARIS -> TOKYO"},
    "LH720": {"status": "Boarding", "gate": "C22", "delay_minutes": 0, "route": "BERLIN -> DUBAI"},
    "JL044": {"status": "On Time", "gate": "D09", "delay_minutes": 0, "route": "TOKYO -> LONDON"},
    "EK521": {"status": "Delayed", "gate": "A03", "delay_minutes": 20, "route": "DUBAI -> PARIS"},
    "QF002": {"status": "Cancelled", "gate": "N/A", "delay_minutes": None, "route": "SYDNEY -> LONDON"},
    "AI301": {"status": "On Time", "gate": "B17", "delay_minutes": 0, "route": "NOIDA -> DUBAI"},
    "BA456": {"status": "Boarding", "gate": "A08", "delay_minutes": 0, "route": "LONDON -> BERLIN"},
    "AF900": {"status": "On Time", "gate": "C11", "delay_minutes": 0, "route": "PARIS -> NEW YORK"},
    "LH88": {"status": "Delayed", "gate": "D02", "delay_minutes": 10, "route": "BERLIN -> LONDON"},
}

# Baggage allowance by fare class.
BAGGAGE_ALLOWANCE = {
    "economy": {"checked_bags": 1, "max_weight_kg": 23, "carry_on": "1 bag + 1 personal item"},
    "premium economy": {"checked_bags": 2, "max_weight_kg": 23, "carry_on": "1 bag + 1 personal item"},
    "business": {"checked_bags": 2, "max_weight_kg": 32, "carry_on": "2 bags + 1 personal item"},
    "first": {"checked_bags": 3, "max_weight_kg": 32, "carry_on": "2 bags + 1 personal item"},
}


# ---------------------------------------------------------------------------
# 2. Tool implementations
# ---------------------------------------------------------------------------

def get_ticket_price(destination_city: str) -> dict:
    """Look up the base round-trip ticket price to a destination city."""
    city = (destination_city or "").strip().upper()
    price = TICKET_PRICES.get(city)
    if price is None:
        return {"destination_city": destination_city, "found": False,
                "message": f"No pricing on file for '{destination_city}'."}
    return {"destination_city": city, "found": True, "price_usd": price}


def get_flight_status(flight_number: str) -> dict:
    """Look up live status/gate/delay info for a flight number."""
    code = (flight_number or "").strip().upper().replace(" ", "")
    info = FLIGHT_STATUS.get(code)
    if info is None:
        return {"flight_number": flight_number, "found": False,
                "message": f"No flight found with number '{flight_number}'."}
    result = {"flight_number": code, "found": True}
    result.update(info)
    return result


def check_baggage_allowance(fare_class: str) -> dict:
    """Look up checked/carry-on baggage allowance for a fare class."""
    fare = (fare_class or "").strip().lower()
    rule = BAGGAGE_ALLOWANCE.get(fare)
    if rule is None:
        return {"fare_class": fare_class, "found": False,
                "message": f"No baggage rule on file for fare class '{fare_class}'. "
                            f"Valid classes: {', '.join(BAGGAGE_ALLOWANCE.keys())}."}
    result = {"fare_class": fare, "found": True}
    result.update(rule)
    return result


# Map of tool name -> python callable, used to dispatch OpenAI function calls.
TOOL_FUNCTIONS = {
    "get_ticket_price": get_ticket_price,
    "get_flight_status": get_flight_status,
    "check_baggage_allowance": check_baggage_allowance,
}

# OpenAI function-calling tool schemas.
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_ticket_price",
            "description": "Get the base round-trip ticket price (USD) to a destination city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "destination_city": {
                        "type": "string",
                        "description": "The destination city, e.g. 'London', 'Tokyo'.",
                    }
                },
                "required": ["destination_city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_flight_status",
            "description": "Get the current status, gate, and delay for a given flight number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_number": {
                        "type": "string",
                        "description": "The flight number, e.g. 'BA249'.",
                    }
                },
                "required": ["flight_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_baggage_allowance",
            "description": "Get the checked and carry-on baggage allowance for a fare class "
                            "(economy, premium economy, business, first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fare_class": {
                        "type": "string",
                        "description": "The fare class, e.g. 'economy' or 'business'.",
                    }
                },
                "required": ["fare_class"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are FlyAssist, a friendly and efficient airline customer support agent. "
    "You help customers with ticket prices, flight status, and baggage allowance questions. "
    "Always use the provided tools to look up real data rather than guessing prices, flight "
    "statuses, or baggage rules. Keep answers concise, professional, and warm. If a tool "
    "reports that something was not found, tell the customer clearly and suggest what "
    "information they could check or provide instead (e.g. correct flight number or city)."
)

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# 3. OpenAI-backed agent loop
# ---------------------------------------------------------------------------

def _run_openai_agent(message: str, history: list) -> str:
    """
    Run the real function-calling agent loop via the OpenAI Python SDK.
    `history` is a list of {"role": ..., "content": ...} dicts (Gradio's
    'messages' format) representing prior turns.
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})

    # Allow a couple of rounds of tool calls before forcing a final answer.
    for _ in range(5):
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
        )
        choice = response.choices[0]
        msg = choice.message

        if msg.tool_calls:
            # Record the assistant's tool-call request, then execute each tool
            # and append its result before asking the model to continue.
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                fn = TOOL_FUNCTIONS.get(fn_name)
                result = fn(**args) if fn else {"error": f"Unknown tool '{fn_name}'"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })
            continue  # let the model see the tool results and respond again

        return msg.content or ""

    return "Sorry, I had trouble completing that request. Could you rephrase it?"


# ---------------------------------------------------------------------------
# 4. Deterministic fallback intent parser (no API key required)
# ---------------------------------------------------------------------------
# This is a clearly-separated rule-based path used ONLY when
# OPENAI_API_KEY is not set (or the OpenAI call fails). It handles the
# same three tool-backed intents using simple regex/keyword matching so
# the agent remains fully demonstrable offline.

_FLIGHT_RE = re.compile(r"\b([A-Z]{2}\d{2,4})\b")
_FARE_CLASSES = list(BAGGAGE_ALLOWANCE.keys())


def _fallback_agent(message: str) -> str:
    text = message.strip()
    upper = text.upper()

    # Intent 1: flight status lookup — look for a flight-number-shaped token.
    # (Match against the original spacing so word boundaries stay intact;
    # punctuation like a trailing '?' is stripped separately.)
    flight_match = _FLIGHT_RE.search(re.sub(r"[^\w\s]", " ", upper))
    if flight_match and ("flight" in text.lower() or "status" in text.lower() or "gate" in text.lower()
                          or flight_match.group(1) in FLIGHT_STATUS):
        result = get_flight_status(flight_match.group(1))
        if not result["found"]:
            return (f"[fallback parser] I couldn't find flight {flight_match.group(1)} in our system. "
                     f"Please double-check the flight number.")
        delay_txt = f", running {result['delay_minutes']} minutes late" if result.get("delay_minutes") else ""
        return (f"[fallback parser] Flight {result['flight_number']} ({result['route']}) is currently "
                f"'{result['status']}'{delay_txt}. Departure gate: {result['gate']}.")

    # Intent 2: ticket price lookup — look for a known city name in the message.
    lower = text.lower()
    if any(kw in lower for kw in ("price", "cost", "ticket", "fare", "how much")):
        for city in TICKET_PRICES:
            if city.lower() in text.lower():
                result = get_ticket_price(city)
                return (f"[fallback parser] A round-trip ticket to {result['destination_city'].title()} "
                        f"starts at ${result['price_usd']}.")
        return ("[fallback parser] I can look up ticket prices — which city are you flying to? "
                f"We currently price: {', '.join(c.title() for c in TICKET_PRICES)}.")

    # Intent 3: baggage allowance lookup — look for a known fare class name.
    if "baggage" in text.lower() or "luggage" in text.lower() or "bag" in text.lower():
        for fare in _FARE_CLASSES:
            if fare in text.lower():
                result = check_baggage_allowance(fare)
                return (f"[fallback parser] {result['fare_class'].title()} fare allows "
                        f"{result['checked_bags']} checked bag(s) up to {result['max_weight_kg']}kg each, "
                        f"plus carry-on: {result['carry_on']}.")
        return ("[fallback parser] Which fare class are you flying — economy, premium economy, "
                "business, or first?")

    # Fallback: no recognized intent.
    return ("[fallback parser] I'm FlyAssist (offline mode). I can help with ticket prices, "
            "flight status, or baggage allowance — try asking things like "
            "'What's the price to Tokyo?', 'Status of flight BA249?', or "
            "'Baggage allowance for business class?'.")


# ---------------------------------------------------------------------------
# 5. Public entry point used by the Gradio UI (and the notebook demo)
# ---------------------------------------------------------------------------

def chat(message: str, history: list = None) -> str:
    """
    Single entry point wired into gr.ChatInterface.

    `history` follows Gradio's 'messages' format: a list of
    {"role": "user"|"assistant", "content": str} dicts for prior turns.
    Uses the real OpenAI function-calling agent when OPENAI_API_KEY is
    set; otherwise transparently falls back to the deterministic parser.
    """
    history = history or []

    if os.environ.get("OPENAI_API_KEY"):
        try:
            return _run_openai_agent(message, history)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully to fallback
            return (f"[warning] Live agent call failed ({exc}); using offline fallback.\n\n"
                     + _fallback_agent(message))

    return _fallback_agent(message)
