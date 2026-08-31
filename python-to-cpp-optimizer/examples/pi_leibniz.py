"""
Reference (intentionally naive) Python implementation.

Computes an approximation of pi using the Leibniz series:

    pi = 4 * sum_{k=0}^{N-1} (-1)^k / (2k + 1)

This is a classic "slow Python" pattern: a pure Python for-loop doing
scalar floating point arithmetic N times, with no vectorization
(no numpy) and no JIT. It is deliberately written the way a lot of
real numerical prototyping code looks -- correct, readable, and slow.
"""


def compute_pi(n_terms: int) -> float:
    """Approximate pi using n_terms of the Leibniz series.

    Args:
        n_terms: number of series terms to sum (larger => more accurate,
            and slower, since this is O(n_terms) scalar Python work).

    Returns:
        Approximation of pi as a Python float.
    """
    pi_over_4 = 0.0
    sign = 1.0
    for k in range(n_terms):
        pi_over_4 += sign / (2 * k + 1)
        sign = -sign
    return 4.0 * pi_over_4


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    print(f"{compute_pi(n):.10f}")
