"""
rag.py — Enterprise Knowledge Worker (RAG)
============================================

A small, fully-local retrieval-augmented generation (RAG) pipeline over a
fictional company's internal documentation (see docs/).

Pipeline stages
----------------
1. Load markdown docs from docs/
2. Chunk each doc by section (markdown headers) / paragraph
3. Embed each chunk into a vector representation
4. Store vectors in a simple local vector index (numpy cosine similarity)
5. At query time: embed the question, retrieve the top-k most similar
   chunks, and generate a final answer

Embedding backend
------------------
This module tries two backends, in order, so the SAME CODE works whether
or not outbound network access to Hugging Face is available:

  1. `sentence-transformers` (model: "all-MiniLM-L6-v2") — a real local
     neural sentence embedding model that runs on CPU. This is the
     preferred, higher-quality path. It requires downloading the model
     weights from Hugging Face on first use.

  2. TF-IDF (`scikit-learn`) — a classic, fully local, no-download
     bag-of-words vectorizer with cosine similarity. This is a legitimate,
     well-established sparse retrieval technique (conceptually similar to
     BM25) and requires no network access at all once scikit-learn is
     installed.

Whichever backend is actually usable in the current environment is
selected automatically at import time and reported via `EMBEDDING_BACKEND`.
In the sandbox this project was built and tested in, outbound access to
huggingface.co is blocked by network policy, so the TF-IDF backend is what
actually ran end-to-end here — see README.md for details. Both are
genuine, working retrieval implementations; neither one fakes results.

Answer generation
------------------
- If `OPENAI_API_KEY` is set in the environment, retrieved chunks are
  passed to an OpenAI chat model as grounding context, and the model is
  asked to answer using ONLY that context and to cite the source
  document(s).
- If no API key is available, `generate_answer()` falls back to a
  template-based answer built directly from the top retrieved chunk(s)
  with an explicit "Source: <doc>" citation. Retrieval itself is 100%
  real in both cases — only the final natural-language phrasing differs.
"""

from __future__ import annotations

import os
import re
import glob
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")


# ---------------------------------------------------------------------------
# 1. Loading and chunking
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single retrievable unit of text plus its provenance metadata."""

    doc_name: str          # e.g. "hr_leave_policy.md"
    section: str           # nearest markdown heading, e.g. "## Sick Leave"
    text: str              # the chunk's raw text (heading + paragraph(s))
    chunk_id: int = field(default=-1)


def load_documents(docs_dir: str = DOCS_DIR) -> List[tuple]:
    """Return a list of (filename, raw_text) for every .md file in docs_dir."""
    paths = sorted(glob.glob(os.path.join(docs_dir, "*.md")))
    docs = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    return docs


def chunk_markdown(doc_name: str, text: str, max_chars: int = 800) -> List[Chunk]:
    """
    Chunk a markdown document by section (## headers), then split any
    section that is still too long into paragraph-sized pieces. This keeps
    each chunk topically coherent (a single policy point / FAQ answer)
    rather than splitting mid-thought, which is what makes retrieval useful.
    """
    # Split on lines starting with '#' (any header level) while keeping the
    # header attached to the section that follows it.
    lines = text.splitlines()
    sections = []  # list of (heading, body_lines)
    current_heading = doc_name  # default heading before the first '#'
    current_body: List[str] = []

    for line in lines:
        if line.strip().startswith("#"):
            if current_body:
                sections.append((current_heading, current_body))
            current_heading = line.strip()
            current_body = []
        else:
            current_body.append(line)
    if current_body:
        sections.append((current_heading, current_body))

    chunks: List[Chunk] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue

        if len(body) <= max_chars:
            paragraphs = [body]
        else:
            # Split long sections into paragraph groups that stay under
            # max_chars, so no single chunk becomes unwieldy.
            raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            paragraphs = []
            buf = ""
            for p in raw_paragraphs:
                if buf and len(buf) + len(p) + 2 > max_chars:
                    paragraphs.append(buf)
                    buf = p
                else:
                    buf = f"{buf}\n\n{p}" if buf else p
            if buf:
                paragraphs.append(buf)

        for para in paragraphs:
            chunk_text = f"{heading}\n{para}" if heading != doc_name else para
            chunks.append(Chunk(doc_name=doc_name, section=heading, text=chunk_text))

    for i, c in enumerate(chunks):
        c.chunk_id = i

    return chunks


def build_corpus(docs_dir: str = DOCS_DIR) -> List[Chunk]:
    """Load every doc in docs_dir and chunk it into a flat list of Chunks."""
    all_chunks: List[Chunk] = []
    for doc_name, text in load_documents(docs_dir):
        doc_chunks = chunk_markdown(doc_name, text)
        for c in doc_chunks:
            c.chunk_id = len(all_chunks)
            all_chunks.append(c)
    return all_chunks


# ---------------------------------------------------------------------------
# 2. Embedding backend selection (sentence-transformers -> TF-IDF fallback)
# ---------------------------------------------------------------------------

EMBEDDING_BACKEND: str = "unset"
_ST_MODEL = None
_TFIDF_VECTORIZER = None

_ST_MODEL_NAME = "all-MiniLM-L6-v2"


def _try_load_sentence_transformers():
    """
    Attempt to load the sentence-transformers model. Returns the loaded
    model on success, or None if the library/model is unavailable for any
    reason (not installed, or the model weights can't be downloaded because
    of a network/firewall policy — common in sandboxed environments).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None

    try:
        model = SentenceTransformer(_ST_MODEL_NAME)
        # Smoke-test encode so a network failure during lazy weight
        # download surfaces here, not later inside the pipeline.
        model.encode(["connectivity smoke test"])
        return model
    except Exception:
        return None


def _init_backend(force: Optional[str] = None):
    """
    Select and initialize the embedding backend once. `force` can be
    "sentence-transformers" or "tfidf" to bypass auto-detection (used by
    tests / demos that want to be explicit).
    """
    global EMBEDDING_BACKEND, _ST_MODEL

    if force == "tfidf":
        EMBEDDING_BACKEND = "tfidf"
        return

    if force == "sentence-transformers" or force is None:
        model = _try_load_sentence_transformers()
        if model is not None:
            _ST_MODEL = model
            EMBEDDING_BACKEND = "sentence-transformers"
            return
        if force == "sentence-transformers":
            raise RuntimeError(
                "sentence-transformers backend was forced but could not be "
                "loaded (library missing or model download failed)."
            )

    EMBEDDING_BACKEND = "tfidf"


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of strings into an (N, D) numpy array of vectors, using
    whichever backend was selected. Vectors are L2-normalized so a plain
    dot product gives cosine similarity.
    """
    global _TFIDF_VECTORIZER

    if EMBEDDING_BACKEND == "unset":
        _init_backend()

    if EMBEDDING_BACKEND == "sentence-transformers":
        vecs = _ST_MODEL.encode(texts, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)

    elif EMBEDDING_BACKEND == "tfidf":
        # TF-IDF vectors are fit once on the corpus (see build_index) and
        # reused (via .transform) for queries, exactly like a real
        # production retrieval system fits its vectorizer/index on the
        # corpus and only *queries* new text at inference time.
        if _TFIDF_VECTORIZER is None:
            raise RuntimeError(
                "TF-IDF vectorizer not fit yet — call build_index() first."
            )
        vecs = _TFIDF_VECTORIZER.transform(texts).toarray().astype(np.float32)

    else:
        raise RuntimeError(f"Unknown embedding backend: {EMBEDDING_BACKEND}")

    # L2-normalize rows so dot product == cosine similarity.
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _fit_tfidf(corpus_texts: List[str]):
    """Fit the module-level TF-IDF vectorizer on the full chunk corpus."""
    global _TFIDF_VECTORIZER
    from sklearn.feature_extraction.text import TfidfVectorizer

    _TFIDF_VECTORIZER = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
    )
    _TFIDF_VECTORIZER.fit(corpus_texts)


# ---------------------------------------------------------------------------
# 3. Local vector index (numpy cosine similarity — no FAISS dependency)
# ---------------------------------------------------------------------------

class VectorIndex:
    """
    A minimal local vector index: stores chunk vectors + metadata in
    memory and retrieves by cosine similarity via numpy. This deliberately
    avoids requiring FAISS (which can be heavy to install in constrained
    sandboxes) — for a demo-scale corpus of a few dozen to a few thousand
    chunks, brute-force cosine similarity with numpy is fast, exact, and
    dependency-light. Swapping in FAISS (`faiss-cpu`) later is a drop-in
    replacement for `.search()` at larger scale.
    """

    def __init__(self):
        self.chunks: List[Chunk] = []
        self.vectors: Optional[np.ndarray] = None  # (N, D), L2-normalized

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]

        if EMBEDDING_BACKEND == "unset":
            _init_backend()
        if EMBEDDING_BACKEND == "tfidf":
            _fit_tfidf(texts)

        self.vectors = embed_texts(texts)

    def search(self, query: str, top_k: int = 3) -> List[tuple]:
        """Return the top_k (chunk, score) pairs most similar to query."""
        if self.vectors is None or len(self.chunks) == 0:
            return []
        q_vec = embed_texts([query])[0]              # (D,)
        scores = self.vectors @ q_vec                 # (N,) cosine sim
        top_idx = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_idx]


# ---------------------------------------------------------------------------
# 4. Answer generation (OpenAI if available, template fallback otherwise)
# ---------------------------------------------------------------------------

def _format_sources(results: List[tuple]) -> str:
    seen = []
    for chunk, _ in results:
        label = f"{chunk.doc_name} ({chunk.section})"
        if label not in seen:
            seen.append(label)
    return "; ".join(seen)


def _template_answer(question: str, results: List[tuple]) -> str:
    """
    Fallback answer generator used when no OPENAI_API_KEY is configured.
    Retrieval is still fully real here — this just formats the top
    retrieved chunk(s) into a readable answer with an explicit citation,
    instead of calling an LLM to paraphrase them.
    """
    if not results:
        return "I couldn't find anything relevant in the knowledge base."

    top_chunk, top_score = results[0]
    body = top_chunk.text
    # Trim the leading heading line if it duplicates the section name, to
    # keep the templated answer readable.
    lines = body.splitlines()
    if lines and lines[0].strip() == top_chunk.section:
        body = "\n".join(lines[1:]).strip()

    snippet = textwrap.shorten(body.replace("\n", " "), width=500, placeholder=" [...]")

    answer = (
        f"{snippet}\n\n"
        f"Source: {top_chunk.doc_name} — {top_chunk.section} "
        f"(similarity {top_score:.2f})"
    )
    return answer


def _openai_answer(question: str, results: List[tuple]) -> str:
    """Generate a grounded answer using the OpenAI Chat Completions API."""
    from openai import OpenAI

    client = OpenAI()

    context_blocks = []
    for chunk, score in results:
        context_blocks.append(
            f"[Source: {chunk.doc_name} | {chunk.section}]\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are an internal knowledge assistant for Meridian Softworks, a "
        "fictional company. Answer the user's question using ONLY the "
        "provided context excerpts. If the answer isn't in the context, "
        "say so clearly. Always cite which source document(s) you used, "
        "e.g. 'Source: hr_leave_policy.md'."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def generate_answer(question: str, results: List[tuple]) -> str:
    """
    Produce a final answer for `question` given retrieved (chunk, score)
    pairs. Uses OpenAI if OPENAI_API_KEY is set, otherwise falls back to a
    template answer built directly from the retrieved chunk(s).
    """
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return _openai_answer(question, results)
        except Exception as e:
            return (
                f"[OpenAI call failed ({e}); falling back to retrieved text]\n\n"
                + _template_answer(question, results)
            )
    return _template_answer(question, results)


# ---------------------------------------------------------------------------
# 5. End-to-end convenience function
# ---------------------------------------------------------------------------

def answer_question(index: VectorIndex, question: str, top_k: int = 3) -> dict:
    """Run the full retrieve -> generate pipeline for one question."""
    results = index.search(question, top_k=top_k)
    answer = generate_answer(question, results)
    return {
        "question": question,
        "retrieved": results,
        "answer": answer,
        "sources": _format_sources(results),
        "backend": EMBEDDING_BACKEND,
    }


if __name__ == "__main__":
    print(f"Loading and chunking docs from {DOCS_DIR} ...")
    chunks = build_corpus()
    print(f"Built {len(chunks)} chunks from {len(set(c.doc_name for c in chunks))} documents.")

    index = VectorIndex()
    index.build(chunks)
    print(f"Embedding backend in use: {EMBEDDING_BACKEND}")

    demo_questions = [
        "How many days of paid annual leave do employees get?",
        "What is the rollback procedure if a deployment causes errors?",
        "Does Meridian Flow support single sign-on?",
        "What is the SLA response time for a P1 support ticket on the Enterprise plan?",
    ]

    for q in demo_questions:
        result = answer_question(index, q, top_k=3)
        print("\n" + "=" * 80)
        print(f"Q: {result['question']}")
        print(f"Top sources: {result['sources']}")
        print(f"A: {result['answer']}")
