"""
app.py
------
Thin launcher script for the Multi-Modal Airline Customer Support Agent's
interactive Gradio UI.

Run locally with:

    export OPENAI_API_KEY=sk-...      # optional — omit to use the offline
                                       # fallback intent parser instead
    export OPENAI_MODEL=gpt-4o-mini   # optional, this is the default
    python app.py

Then open the local URL Gradio prints (typically http://127.0.0.1:7860).

This script is intentionally NOT executed by the notebook (demo.launch()
starts a blocking web server), so it lives here as a standalone entry
point for local/manual use.
"""

import gradio as gr

from agent import chat

if __name__ == "__main__":
    demo = gr.ChatInterface(
        fn=chat,
        title="FlyAssist - Airline Customer Support",
        description=(
            "Ask about ticket prices, flight status, or baggage allowance. "
            "Set OPENAI_API_KEY for the full LLM function-calling agent, or "
            "leave it unset to try the offline rule-based fallback."
        ),
        examples=[
            "What's the price of a ticket to Tokyo?",
            "What's the status of flight BA249?",
            "What's the baggage allowance for business class?",
            "Is flight AF178 delayed?",
        ],
    )
    demo.launch()
