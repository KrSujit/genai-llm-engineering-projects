"""
optimizer.py
============

Core pipeline for the Python -> C++ Code Optimizer:

    1. translate_to_cpp(...)   Python source  -> equivalent C++ source
    2. compile_cpp(...)        C++ source     -> compiled binary (g++ -O3)
    3. run_cpp(...)            compiled binary -> (result, wall_time_seconds)
    4. run_python(...)         Python callable -> (result, wall_time_seconds)
    5. benchmark(...)          ties it all together and prints a report

Translation strategy
---------------------
If the environment variable OPENAI_API_KEY is set, `translate_to_cpp`
calls an LLM (OpenAI Chat Completions) and asks it to produce a
correct, -O3-friendly C++ translation of the given Python function.

If no API key is available, `translate_to_cpp` falls back to a
HAND-WRITTEN, manually-verified C++ translation for the requested
example. This is the fully offline / demoable code path used in this
repo's notebook (no network access, no API key required) -- but the
translation is genuinely equivalent to the Python reference, not a
stub. With an API key set, the exact same call site instead produces
an LLM-generated translation of the same Python source.
"""

from __future__ import annotations

import os
import subprocess
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------
# Hand-written fallback C++ translations (used when OPENAI_API_KEY is unset)
# --------------------------------------------------------------------------
# Each of these is a direct, line-for-line-equivalent translation of the
# matching function in examples/*.py: same algorithm, same iteration order,
# same floating point operations (for pi_leibniz) so results match the
# Python reference to high precision. They compile as standalone programs
# that read one integer argument (argc/argv) and print the result.

_FALLBACK_CPP: dict[str, str] = {
    "pi_leibniz": textwrap.dedent(
        """\
        // Hand-written C++ translation of examples/pi_leibniz.py::compute_pi
        // (used because OPENAI_API_KEY is not set -- see optimizer.py).
        // Direct, term-for-term translation of the Leibniz series loop:
        // same operation order and same double-precision arithmetic as
        // the Python reference, so results agree to ~1e-9.
        #include <cstdio>
        #include <cstdlib>

        double compute_pi(long long n_terms) {
            double pi_over_4 = 0.0;
            double sign = 1.0;
            for (long long k = 0; k < n_terms; ++k) {
                pi_over_4 += sign / (2.0 * static_cast<double>(k) + 1.0);
                sign = -sign;
            }
            return 4.0 * pi_over_4;
        }

        int main(int argc, char** argv) {
            long long n_terms = (argc > 1) ? atoll(argv[1]) : 1000000LL;
            double pi = compute_pi(n_terms);
            std::printf("%.10f\\n", pi);
            return 0;
        }
        """
    ),
    "count_primes": textwrap.dedent(
        """\
        // Hand-written C++ translation of examples/count_primes.py::count_primes
        // (used because OPENAI_API_KEY is not set -- see optimizer.py).
        // Same trial-division-up-to-sqrt(n) algorithm as the Python
        // reference, no algorithmic shortcuts added, so the primality
        // test does exactly the same work per candidate.
        #include <cstdio>
        #include <cstdlib>

        long long count_primes(long long limit) {
            long long count = 0;
            for (long long n = 2; n < limit; ++n) {
                bool is_prime = true;
                for (long long i = 2; i * i <= n; ++i) {
                    if (n % i == 0) {
                        is_prime = false;
                        break;
                    }
                }
                if (is_prime) {
                    count++;
                }
            }
            return count;
        }

        int main(int argc, char** argv) {
            long long limit = (argc > 1) ? atoll(argv[1]) : 100000LL;
            std::printf("%lld\\n", count_primes(limit));
            return 0;
        }
        """
    ),
}


def _llm_translate(python_source: str, example_name: str) -> str:
    """Call an LLM to translate python_source into equivalent C++.

    Only invoked when OPENAI_API_KEY is set. Requires the `openai`
    package (see requirements.txt).
    """
    from openai import OpenAI  # imported lazily so this module still

    # imports fine when the package isn't installed and no key is set.
    client = OpenAI()

    system_prompt = (
        "You are an expert C++ performance engineer. You translate Python "
        "numerical functions into equivalent, correct, high-performance C++."
    )
    user_prompt = f"""\
Translate the following Python function into a standalone C++17 program.

Requirements:
- Preserve the exact algorithm and floating point / integer semantics
  (same loop structure and same arithmetic operations, so results match
  the Python version to high precision -- do not "improve" the algorithm,
  e.g. do not add a sieve for prime counting or a closed-form series
  acceleration for pi; the point is a faithful, optimizer-friendly
  translation, not an algorithmic rewrite).
- The C++ program must read a single integer command-line argument
  (argc/argv) corresponding to the Python function's single integer
  argument, compute the result, and print it to stdout: a fixed-point
  number with 10 decimal digits for float/double results (printf
  "%.10f\\n"), or a plain integer for integer results (printf "%lld\\n").
- Write code that compiles cleanly with `g++ -O3 -std=c++17` and is
  friendly to -O3 optimization (plain loops, primitive types, no
  unnecessary allocations).
- Output ONLY the raw C++ source code, no markdown fences, no
  explanation.

Python source:
```python
{python_source}
```
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    cpp_source = response.choices[0].message.content.strip()
    # Strip markdown fences defensively in case the model adds them anyway.
    if cpp_source.startswith("```"):
        lines = cpp_source.splitlines()
        lines = lines[1:] if lines[0].startswith("```") else lines
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cpp_source = "\n".join(lines)
    return cpp_source


def translate_to_cpp(python_source: str, example_name: str) -> str:
    """Translate a Python numerical function into equivalent C++ source.

    Args:
        python_source: the full text of the Python reference implementation.
        example_name: key identifying which bundled example this is
            ("pi_leibniz" or "count_primes"). Used to select the
            hand-written fallback when no LLM is available.

    Returns:
        C++ source code implementing the same function, as a standalone
        program with a `main` that reads one integer CLI argument.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return _llm_translate(python_source, example_name)

    if example_name not in _FALLBACK_CPP:
        raise ValueError(
            f"No fallback C++ translation available for example "
            f"'{example_name}' and OPENAI_API_KEY is not set."
        )
    return _FALLBACK_CPP[example_name]


# --------------------------------------------------------------------------
# Compilation and execution
# --------------------------------------------------------------------------


@dataclass
class CompileResult:
    success: bool
    binary_path: Path | None
    stdout: str
    stderr: str


def g_plus_plus_available() -> bool:
    """Return True iff a g++ compiler is on PATH."""
    try:
        subprocess.run(
            ["g++", "--version"], capture_output=True, check=True, timeout=10
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


def compile_cpp(cpp_source: str, work_dir: Path, binary_name: str = "prog") -> CompileResult:
    """Write cpp_source to work_dir and compile it with g++ -O3.

    Returns a CompileResult with success flag, path to the resulting
    binary (if successful), and captured compiler stdout/stderr.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    src_path = work_dir / f"{binary_name}.cpp"
    bin_path = work_dir / binary_name
    src_path.write_text(cpp_source)

    proc = subprocess.run(
        ["g++", "-O3", "-std=c++17", "-o", str(bin_path), str(src_path)],
        capture_output=True,
        text=True,
    )
    success = proc.returncode == 0 and bin_path.exists()
    return CompileResult(
        success=success,
        binary_path=bin_path if success else None,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def run_cpp(binary_path: Path, arg: str) -> tuple[str, float]:
    """Run a compiled C++ binary with one CLI argument, timing it externally.

    Returns (stdout_text_stripped, wall_clock_seconds). The timing is a
    plain external wall-clock measurement around the whole subprocess
    (process spawn + compute + teardown), which is the same kind of
    "time this command" measurement you'd get from the shell -- for
    these examples the compute dominates process overhead once N is
    reasonably large.
    """
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(binary_path), arg], capture_output=True, text=True, check=True
    )
    elapsed = time.perf_counter() - t0
    return proc.stdout.strip(), elapsed


def run_python(func: Callable, *args) -> tuple[object, float]:
    """Call func(*args) once, timing it with perf_counter.

    Returns (result, wall_clock_seconds).
    """
    t0 = time.perf_counter()
    result = func(*args)
    elapsed = time.perf_counter() - t0
    return result, elapsed


# --------------------------------------------------------------------------
# Benchmark report
# --------------------------------------------------------------------------


@dataclass
class BenchmarkRow:
    example: str
    python_result: object
    cpp_result: object
    python_seconds: float
    cpp_seconds: float

    @property
    def speedup(self) -> float:
        if self.cpp_seconds <= 0:
            return float("inf")
        return self.python_seconds / self.cpp_seconds


def print_benchmark_table(rows: list[BenchmarkRow]) -> None:
    """Print a plain-text before/after comparison table."""
    header = f"{'Example':<15}{'Python (s)':>14}{'C++ (s)':>14}{'Speedup':>12}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for row in rows:
        print(
            f"{row.example:<15}{row.python_seconds:>14.4f}"
            f"{row.cpp_seconds:>14.4f}{row.speedup:>10.1f}x"
        )
