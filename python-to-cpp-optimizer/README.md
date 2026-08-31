# Python-to-C++ Code Optimizer

LLM-driven code translation that converts slow, pure-Python numerical
functions into equivalent, optimized C++ — compiled, run, correctness-checked
against the Python original, and benchmarked, end to end.

This is a portfolio project demonstrating a practical LLM-engineering
pattern: using an LLM as a *code translator* for a well-scoped,
verifiable task (numerical Python → numerical C++), with automated
compilation, execution, and a correctness gate before any performance
claim is trusted.

## Overview

Given a Python function that does slow, scalar numerical work (a
`for`-loop-heavy computation with no vectorization), the pipeline:

1. Translates it into an equivalent C++ implementation.
2. Compiles the C++ with `g++ -O3`.
3. Runs both the Python and the compiled C++ version on identical input.
4. **Asserts the two outputs match** before reporting anything.
5. Prints a before/after wall-clock benchmark table with the real
   measured speedup.

Two example workloads are included and both are run end-to-end in
`notebook.ipynb`:

- `pi_leibniz` — approximates π via the Leibniz series
  (`4 * Σ (-1)^k / (2k+1)`), summed with a plain Python loop.
- `count_primes` — counts primes below a limit using naive trial
  division up to `sqrt(n)`.

Both are intentionally "unoptimized Python" — the kind of straightforward
prototyping code that's easy to write and easy to translate faithfully,
which makes them good, honest demonstration cases: the speedup comes from
compilation and static typing, not from a smarter algorithm slipped in
during translation.

## Architecture

```
                 ┌─────────────────────────┐
 examples/*.py   │   translate_to_cpp()     │   *.cpp source
 (Python ref) ───▶  OPENAI_API_KEY set?     ├──────────────┐
                 │   yes -> call LLM        │              │
                 │   no  -> hand-written    │              │
                 │         fallback C++     │              │
                 └─────────────────────────┘              ▼
                                                  ┌──────────────────┐
                                                  │   compile_cpp()   │
                                                  │  g++ -O3 -std=c++17│
                                                  └─────────┬────────┘
                                                             │ binary
                        ┌────────────────────────────────────┴──────────┐
                        ▼                                               ▼
               run_python(func, N)                             run_cpp(binary, N)
               (time.perf_counter)                              (subprocess + timing)
                        │                                               │
                        └──────────────────┬────────────────────────────┘
                                            ▼
                              assert results match (correctness gate)
                                            │
                                            ▼
                              print_benchmark_table()  ← real measured numbers
```

`optimizer.py` implements every box above as a small, composable
function (`translate_to_cpp`, `compile_cpp`, `run_cpp`, `run_python`,
`print_benchmark_table`) so the same pipeline can be pointed at a new
example by adding a Python reference file plus (if not using the LLM
path) a fallback C++ translation.

### Translation strategy: LLM path vs. fallback path

`translate_to_cpp(python_source, example_name)`:

- **If `OPENAI_API_KEY` is set**, it calls the OpenAI Chat Completions
  API (`gpt-4o-mini`, temperature 0) with a prompt that asks for a
  faithful, `-O3`-friendly C++ translation — same algorithm, same
  argument/return contract, no algorithmic "improvements" — and returns
  the generated source.
- **If no API key is present**, it returns a hand-written, manually
  verified C++ translation bundled in `optimizer.py` (`_FALLBACK_CPP`).
  This is not a stub or a placeholder: it's a genuine, line-for-line
  equivalent translation of each Python reference, used specifically so
  this project is fully demoable offline, with no API key and no network
  access required. The notebook run in this repo used this fallback path
  (see the "OPENAI_API_KEY set: False" output in `notebook.ipynb`).

Both code paths produce output through the exact same downstream
pipeline (`compile_cpp` → `run_cpp` → correctness check → benchmark), so
switching from the fallback to the LLM path is a one-line environment
change (`export OPENAI_API_KEY=...`), not a different code path.

## Tech Stack

- **Python 3.11** — reference implementations, orchestration, timing.
- **g++ (GCC 13)** — compiles translated C++ with `-O3 -std=c++17`.
  **System dependency**, not a pip package — see Setup below.
- **OpenAI API** (`openai` Python package, optional) — LLM-generated
  translation path when `OPENAI_API_KEY` is set. Not required to run the
  notebook; the project is fully functional offline via the fallback
  translations.
- **Jupyter / nbconvert** — the executable notebook deliverable.

## Setup

```bash
# 1. System dependency: a C++ compiler. On Debian/Ubuntu:
sudo apt-get update && sudo apt-get install -y g++
g++ --version   # confirm it's on PATH

# 2. Python dependencies
pip install -r requirements.txt
pip install jupyter nbconvert   # only needed to run/re-execute the notebook

# 3. (Optional) enable the LLM translation path
export OPENAI_API_KEY=sk-...
# If unset, translate_to_cpp() automatically uses the hand-written
# fallback C++ translations instead — no error, no degraded demo.
```

## Usage

Run the full pipeline from the command line for either bundled example:

```python
from pathlib import Path
import optimizer as opt
import sys; sys.path.insert(0, "examples")
import pi_leibniz

src = Path("examples/pi_leibniz.py").read_text()
cpp_source = opt.translate_to_cpp(src, "pi_leibniz")

compiled = opt.compile_cpp(cpp_source, Path("build"), "pi_leibniz")
assert compiled.success, compiled.stderr

py_result, py_seconds = opt.run_python(pi_leibniz.compute_pi, 30_000_000)
cpp_stdout, cpp_seconds = opt.run_cpp(compiled.binary_path, "30000000")

assert round(py_result, 6) == round(float(cpp_stdout), 6)  # correctness gate

opt.print_benchmark_table([opt.BenchmarkRow(
    "pi_leibniz", py_result, cpp_stdout, py_seconds, cpp_seconds,
)])
```

Or open `notebook.ipynb` for the full, already-executed, narrated
walkthrough of both examples. To re-run it yourself:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

## Example Walkthrough (real measured numbers from `notebook.ipynb`)

These are the actual outputs baked into `notebook.ipynb` from an
execution on the machine used to build this project — not projected or
invented figures.

**Example 1 — `pi_leibniz`, N = 30,000,000 series terms**

| | Result | Time |
|---|---|---|
| Python (naive loop) | `3.1415926203` | `1.5085 s` |
| C++ (`g++ -O3`) | `3.1415926203` | `0.0370 s` |

Correctness check passed (results match to 6 decimal places). **Measured
speedup: 40.8x.**

**Example 2 — `count_primes`, limit = 400,000**

| | Result | Time |
|---|---|---|
| Python (trial division) | `33860` | `0.6830 s` |
| C++ (`g++ -O3`) | `33860` | `0.0594 s` |

Correctness check passed (exact integer match). **Measured speedup: 11.5x.**

```
Example            Python (s)       C++ (s)     Speedup
-------------------------------------------------------
pi_leibniz             1.5085        0.0370      40.8x
count_primes           0.6830        0.0594      11.5x
```

The pi example shows a larger speedup than the prime-counting example
because its inner loop is pure floating-point arithmetic (division,
addition, sign flip) with no branching — exactly the kind of code `-O3`
optimizes most aggressively (tight register allocation, no interpreter
dispatch overhead per operation). The prime-counting loop has a
data-dependent branch and an inner `while`, so there's less headroom for
the compiler, though the speedup is still substantial. Re-running on a
different machine, under different load, or with different N will
produce different absolute numbers — rerun the notebook to get numbers
for your environment; don't assume these figures transfer.

## Limitations & Future Work

- **Two example workloads.** The pipeline is general (any Python
  function with a single numeric argument and numeric return value that
  can be translated to a standalone C++ program), but only `pi_leibniz`
  and `count_primes` are wired up. Adding a new example currently means
  writing a Python reference file and, for the offline fallback path, a
  matching hand-written C++ translation.
- **Fallback translations are hand-written, not LLM-generated in this
  run.** No `OPENAI_API_KEY` was available in the environment used to
  build and execute this notebook, so all translations shown here went
  through the fallback path, not the LLM. The LLM path is implemented
  and would be exercised automatically the moment an API key is set —
  but its output has not been benchmarked here.
- **No correctness fuzzing.** The correctness check compares outputs on
  one input size per example, not a range of inputs / edge cases (e.g.
  N=0, negative input, overflow at very large N). A production version
  of this pipeline would run several input sizes and edge cases before
  trusting a translation.
- **Timing methodology is simple wall-clock, single run.** `run_cpp`
  times the whole subprocess (including process spawn) with one
  `time.perf_counter()` measurement; `run_python` times one direct
  in-process call. No repeated-trial averaging, warm-up runs, or
  statistical confidence interval — fine for a clear demo, not rigorous
  benchmarking methodology. A future version could add multiple trials with
  median/stdev reporting (e.g. via `timeit`) and separate the C++
  process-spawn overhead from pure compute time.
- **Restricted problem shape.** This works well for self-contained,
  numeric, loop-heavy functions. It does not attempt to translate
  arbitrary Python (object-oriented code, dynamic typing tricks, library
  calls like numpy/pandas, I/O, exceptions) — that's a much harder
  translation problem and out of scope here.
- **No LLM translation validation loop.** If the LLM path were used and
  produced C++ that failed to compile or gave a wrong answer, the current
  code just surfaces the compiler error / assertion failure rather than
  automatically retrying with the error fed back to the model — a
  natural next step (compile-fix-retry loop) for making the LLM path
  robust in practice.
