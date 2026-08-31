"""
transcribe.py
=============

Audio -> text transcription layer for the Meeting Minutes & Action Item
Generator.

This module documents and implements TWO real transcription backends:

1. OpenAI Whisper API (closed-source, hosted) via `openai.audio.transcriptions.create`
   - Simplest to operate, no local GPU/CPU cost, pay-per-minute.
   - Requires network access and OPENAI_API_KEY.

2. Local Whisper (open-source) via either the `openai-whisper` package or the
   faster and lighter `faster-whisper` package (CTranslate2 backend).
   - Runs fully offline, no per-minute cost, but needs local compute
     (a modest GPU is recommended for anything above the "base" model size)
   - Good fit for scenarios with data-residency / confidentiality constraints
     that make sending audio to a third-party API undesirable — a common
     concern in enterprise SAP engagements.

This is the "open-source vs closed-source" half of the two-stage pipeline
described in the README: we combine an (optionally) open-source
transcription model with a closed-source LLM for the structuring stage
(or vice versa, depending on what's available/desired) so the project
demonstrates both ends of the GenAI tooling spectrum rather than locking
into a single vendor.

NOTE ON THIS PORTFOLIO DEMO
----------------------------
No real audio file ships with this repository, so the accompanying notebook
does NOT call `transcribe()`. Instead it loads `sample_transcript.txt`, a
hand-written transcript formatted the way a Whisper transcription would look
(with timestamps and speaker turns), and feeds that directly into the
structuring stage (see `minutes.py`). The `transcribe()` function below is
kept fully implemented and documented so the transcription stage of the
pipeline is complete and could be pointed at a real .wav/.mp3/.m4a file with
no code changes — see the README's "Usage" section for how to do that.
"""

from __future__ import annotations

import os
from pathlib import Path


def transcribe(
    audio_path: str,
    backend: str = "openai_api",
    model_size: str = "base",
    language: str | None = None,
) -> str:
    """
    Transcribe an audio file to plain text.

    Parameters
    ----------
    audio_path : str
        Path to a local audio file (wav, mp3, m4a, flac, ...). Passed
        straight through to whichever backend is selected.
    backend : str
        One of:
          - "openai_api"      : closed-source, hosted Whisper via the
                                 OpenAI API (openai.audio.transcriptions.create).
          - "openai_whisper"  : open-source, local Whisper via the
                                 `openai-whisper` pip package (runs on CPU/GPU).
          - "faster_whisper"  : open-source, local Whisper via the
                                 `faster-whisper` pip package (CTranslate2 —
                                 typically 4x faster and lower memory than
                                 openai-whisper for the same model size).
    model_size : str
        Only used for the local backends. One of "tiny", "base", "small",
        "medium", "large-v3", etc. Larger = more accurate, slower, more RAM/VRAM.
    language : str, optional
        ISO-639-1 language hint (e.g. "en"). Left as None to let Whisper
        auto-detect the language from the audio.

    Returns
    -------
    str
        The transcribed text.

    Raises
    ------
    FileNotFoundError
        If `audio_path` does not exist.
    ValueError
        If an unknown backend is requested.
    RuntimeError
        If the selected backend's SDK is not installed, or (for the API
        backend) no API key is configured.

    Notes
    -----
    This function performs REAL calls to the underlying libraries/APIs and
    is safe to call in a real deployment with a real audio file. It is not
    exercised by the accompanying notebook because no audio asset ships
    with this portfolio project (see module docstring).
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}. Point this at a real "
            "recording (wav/mp3/m4a/flac) to run transcription for real."
        )

    if backend == "openai_api":
        return _transcribe_openai_api(path, language=language)
    elif backend == "openai_whisper":
        return _transcribe_openai_whisper_local(path, model_size=model_size, language=language)
    elif backend == "faster_whisper":
        return _transcribe_faster_whisper_local(path, model_size=model_size, language=language)
    else:
        raise ValueError(
            f"Unknown backend '{backend}'. Expected one of: "
            "'openai_api', 'openai_whisper', 'faster_whisper'."
        )


def _transcribe_openai_api(path: Path, language: str | None = None) -> str:
    """Closed-source path: hosted Whisper via the OpenAI API."""
    try:
        import openai
    except ImportError as e:
        raise RuntimeError(
            "The 'openai' package is required for backend='openai_api'. "
            "Install it with: pip install openai"
        ) from e

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set in the environment. Set it, e.g.:\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "before calling transcribe(backend='openai_api')."
        )

    client = openai.OpenAI(api_key=api_key)

    with open(path, "rb") as audio_file:
        # whisper-1 is OpenAI's hosted Whisper transcription model.
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=language,  # None => auto-detect
            response_format="text",
        )

    # response_format="text" returns a plain string; other formats
    # (e.g. "verbose_json") would return an object with .text plus
    # segment-level timestamps.
    return str(response)


def _transcribe_openai_whisper_local(
    path: Path, model_size: str = "base", language: str | None = None
) -> str:
    """Open-source path: local Whisper via the `openai-whisper` package."""
    try:
        import whisper  # from the `openai-whisper` pip package
    except ImportError as e:
        raise RuntimeError(
            "The 'openai-whisper' package is required for "
            "backend='openai_whisper'. Install it with: pip install openai-whisper "
            "(also requires ffmpeg on PATH)."
        ) from e

    model = whisper.load_model(model_size)
    result = model.transcribe(str(path), language=language)
    return result["text"].strip()


def _transcribe_faster_whisper_local(
    path: Path, model_size: str = "base", language: str | None = None
) -> str:
    """
    Open-source path: local Whisper via the `faster-whisper` package
    (CTranslate2 backend — lower memory footprint and faster inference
    than `openai-whisper` for an equivalent model size and accuracy).
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError(
            "The 'faster-whisper' package is required for "
            "backend='faster_whisper'. Install it with: pip install faster-whisper "
            "(also requires ffmpeg on PATH)."
        ) from e

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _info = model.transcribe(str(path), language=language)
    return " ".join(segment.text.strip() for segment in segments)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_path> [backend]")
        sys.exit(1)

    audio_file_path = sys.argv[1]
    chosen_backend = sys.argv[2] if len(sys.argv) > 2 else "openai_api"
    text = transcribe(audio_file_path, backend=chosen_backend)
    print(text)
