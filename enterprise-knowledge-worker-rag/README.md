# Enterprise Knowledge Worker (RAG)

A retrieval-augmented generation (RAG) assistant that becomes an expert on
a company's internal documentation — HR policies, engineering runbooks,
product FAQs, and onboarding guides — and answers employee questions with
citations back to the source document.

Built to run **fully locally, with no paid API key required**. Every
retrieval step in this repo is real: real documents, real chunking, real
vector embeddings, real cosine-similarity search. An OpenAI key is
optional and only affects the final answer-phrasing step.

## Overview

Enterprises sit on piles of internal Markdown, wikis, and PDFs that answer
90% of employee questions — if anyone can find the right paragraph. This
project simulates that problem at small scale with a fictional company,
**Meridian Softworks**, and its fictional product, **Meridian Flow**:

- 9 short internal documents in [`docs/`](./docs) covering HR leave
  policy, expense policy, remote work policy, an engineering deployment
  runbook, an on-call runbook, an IT security policy, a product FAQ, a
  customer-support escalation guide, and a new-hire onboarding guide.
- A local RAG pipeline ([`rag.py`](./rag.py)) that chunks those docs,
  embeds the chunks, indexes them, and answers natural-language questions
  with a cited source.
- A notebook ([`notebook.ipynb`](./notebook.ipynb)) that builds the index
  and runs 9 example questions end-to-end, with all outputs baked in.

> **This is a demo, not a real company.** Every document under `docs/` is
> explicitly labeled as fictional and describes a made-up company created
> only for this portfolio project.

## Architecture

```
docs/*.md
   │  load
   ▼
chunk by section (## headers) → paragraph-split if a section is long
   │
   ▼
embed each chunk  ──────────────►  local vector index (numpy, cosine sim)
   │  (sentence-transformers,                  ▲
   │   or TF-IDF fallback)                      │  top-k search
   │                                             │
user question ──► embed question ───────────────┘
                                                  │
                                                  ▼
                                      generate final answer
                              (OpenAI if OPENAI_API_KEY is set,
                               else a template built from the
                               top retrieved chunk) + citation
```

Concretely, in [`rag.py`](./rag.py):

1. **`load_documents()` / `chunk_markdown()` / `build_corpus()`** — read
   every `.md` file in `docs/` and split it into `Chunk` objects, one per
   section (or per paragraph group, for long sections), each tagged with
   its source document name and heading.
2. **`embed_texts()`** — turns a list of strings into L2-normalized
   vectors, using whichever embedding backend was auto-selected (see
   below).
3. **`VectorIndex`** — a small in-memory index: `.build()` embeds and
   stores all chunk vectors, `.search()` embeds a query and returns the
   top-k chunks by cosine similarity (a plain dot product on normalized
   vectors — no FAISS dependency needed at this scale, though swapping in
   `faiss-cpu` later is a drop-in replacement for `.search()`).
4. **`generate_answer()`** — takes the retrieved chunks and produces a
   final answer, either via the OpenAI API (grounded, LLM-phrased, cited)
   or via a template fallback (the real retrieved text plus an explicit
   `Source: <doc>` citation).
5. **`answer_question()`** — the end-to-end convenience wrapper used by
   the notebook and the `if __name__ == "__main__"` demo in `rag.py`.

### Embedding backend: automatic fallback

`rag.py` tries two backends, in this order, at index-build time:

1. **`sentence-transformers`** (`all-MiniLM-L6-v2`) — a real local neural
   sentence-embedding model that runs entirely on CPU with no ongoing
   network use once its weights are cached. This is the preferred,
   higher-quality path.
2. **TF-IDF** (`scikit-learn`) — a classic, fully local, no-download
   bag-of-words vectorizer with cosine similarity (conceptually similar to
   BM25-style sparse retrieval). Used automatically if
   `sentence-transformers` can't be imported *or* its model weights can't
   be downloaded.

**Honest note on this repo's own execution:** the sandbox this project was
built and tested in blocks outbound network access to `huggingface.co` by
organizational policy (confirmed via a direct connectivity test — see
commit history / build notes). So the baked-in outputs in
[`notebook.ipynb`](./notebook.ipynb) were produced by the **TF-IDF
fallback path**, not `sentence-transformers`. The code for the
`sentence-transformers` path is real, ships in this repo, and will be
picked up automatically and used instead the moment it's run somewhere
with Hugging Face access (e.g. `pip install sentence-transformers` and
re-run — no code changes needed). This is exactly the kind of
environment-dependent behavior called out explicitly rather than glossed
over: retrieval quality in the notebook reflects TF-IDF, not the neural
embedding model.

Both paths are genuine, working retrieval — across all 9 example questions
in the notebook, TF-IDF retrieval correctly surfaces the right document
and section as the #1 result. Its known weakness (relying on literal word
overlap rather than semantic meaning) is discussed under Limitations.

### Answer generation

- **With `OPENAI_API_KEY` set:** `generate_answer()` sends the top
  retrieved chunks as context to an OpenAI chat model
  (`gpt-4o-mini` by default, override with `OPENAI_MODEL`) with an
  instruction to answer only from that context and cite the source
  document. If the API call fails for any reason, it prints the error and
  falls back to the template answer below rather than crashing.
- **Without an API key (this repo's baked-in run):** `generate_answer()`
  falls back to a template: it takes the single top-ranked retrieved
  chunk, trims it to a readable length, and appends an explicit
  `Source: <doc> — <section> (similarity <score>)` line. No text is
  invented — it's the real retrieved passage, not a paraphrase.

## Tech Stack

| Component | Library |
|---|---|
| Embeddings (preferred) | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Embeddings (fallback, used in this repo's baked run) | `scikit-learn` `TfidfVectorizer` |
| Vector index | `numpy` (brute-force cosine similarity) |
| Answer generation (optional) | `openai` (`gpt-4o-mini`) |
| Notebook | `jupyter` / `nbconvert` |
| Demo table | `pandas` |

## Setup

```bash
cd enterprise-knowledge-worker-rag
pip install -r requirements.txt
```

Optional — to use LLM-generated, cited answers instead of the template
fallback:

```bash
export OPENAI_API_KEY="sk-..."
```

No key is required for the retrieval pipeline itself, or for the fallback
answer path.

## Usage

**Run the built-in demo script** (chunks the docs, builds the index, and
answers 4 sample questions):

```bash
python3 rag.py
```

**Use it from Python:**

```python
import rag

chunks = rag.build_corpus()          # load + chunk docs/
index = rag.VectorIndex()
index.build(chunks)                  # embed + index

result = rag.answer_question(index, "How many days of annual leave do I get?")
print(result["answer"])
print(result["sources"])
```

**Run the notebook end-to-end yourself:**

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

The version committed in this repo already has its outputs baked in, so
you can also just open `notebook.ipynb` and read it without re-running
anything.

## Example Walkthrough

**Question:** *"What is the meal per diem for business travel in a
high-cost city?"*

**Retrieval** — top chunk returned by the vector index (cosine similarity
0.36 under the TF-IDF backend), from `docs/hr_expense_policy.md`, section
`## Meal Per Diems`:

> Employees traveling for business receive a daily meal per diem of **$75**
> in standard cities and **$95** in high-cost cities, covering breakfast,
> lunch, and dinner combined. Per diems do not require itemized receipts
> but do require a note of the date and city.

**Final answer** (template fallback path, no `OPENAI_API_KEY` set):

> Employees traveling for business receive a daily meal per diem of **$75**
> in standard cities and **$95** in high-cost cities, covering breakfast,
> lunch, and dinner combined. Per diems do not require itemized receipts
> but do require a note of the date and city.
>
> **Source: hr_expense_policy.md — ## Meal Per Diems (similarity 0.36)**

With `OPENAI_API_KEY` set, the same retrieved chunk would instead be
handed to an LLM, which would phrase a direct answer ("$95 per day for
high-cost cities") while still citing `hr_expense_policy.md` — the
retrieval step above is identical either way.

See `notebook.ipynb` for 8 more worked examples spanning every document in
the knowledge base (on-call compensation, deployment windows, SSO support,
MFA requirements, onboarding compliance training, home-office stipend, and
support-credit policy).

## Limitations & Future Work

- **Toy-scale corpus.** 9 documents and ~80 chunks is enough to prove the
  pipeline works, not enough to stress-test it. A real deployment would
  index thousands of documents from Confluence, SharePoint, Google
  Workspace, or a wiki, likely via a proper document-ingestion connector
  rather than a flat `docs/` folder.
- **TF-IDF is lexical, not semantic.** When run without Hugging Face
  access (as in this repo's baked notebook), the fallback backend matches
  on literal word/n-gram overlap. This works well for this small,
  policy-style corpus (all 9 demo questions retrieve the correct top
  chunk), but it will miss paraphrased questions that don't share
  vocabulary with the source text — e.g. a question using "time off" when
  the doc says "leave" could rank lower than it should. The
  `sentence-transformers` path in this same codebase fixes that by
  matching on meaning rather than words, and is used automatically
  whenever the embedding model can be downloaded.
- **No access control.** This demo has no concept of which employee is
  allowed to see which document. A real internal knowledge assistant needs
  document-level or field-level permissions enforced *before* retrieval —
  never let a vector search surface a chunk the asking user isn't
  authorized to read, even in system prompts.
- **No reranking.** Retrieval here is a single cosine-similarity pass. A
  production system would typically retrieve a larger candidate set (e.g.
  top 20) and rerank with a cross-encoder or an LLM-based reranker before
  passing the final top-k to the generator, which meaningfully improves
  precision on ambiguous questions.
- **Single-hop retrieval only.** Questions that require combining facts
  from two unrelated sections (e.g. "how does the on-call stipend compare
  to the home-office stipend?") aren't handled specially — this pipeline
  returns each relevant chunk independently rather than reasoning across
  documents.
- **No answer evaluation / groundedness checking.** There's no automatic
  check that a generated answer stays faithful to the retrieved context
  (e.g. via a groundedness classifier) — worth adding before trusting this
  in a real HR/IT/Support context, especially on the LLM-generation path.
- **Static index.** The vector index is rebuilt from scratch each run;
  a real system would persist it and support incremental re-indexing as
  documents change, plus versioning so stale answers can be traced back to
  an outdated document revision.
