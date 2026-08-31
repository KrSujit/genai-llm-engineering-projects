"""
Reference (intentionally naive) Python implementation.

Counts the number of primes strictly below `limit` using simple
trial division up to sqrt(n) for every candidate. No sieve, no
early-exit tricks beyond the sqrt bound, no numpy -- again, the kind
of straightforward-but-slow numerical loop that shows up constantly
in real Python prototyping code.
"""


def count_primes(limit: int) -> int:
    """Count primes n with 2 <= n < limit using trial division.

    Args:
        limit: exclusive upper bound to check for primality.

    Returns:
        Number of primes found in [2, limit).
    """
    count = 0
    for n in range(2, limit):
        is_prime = True
        i = 2
        while i * i <= n:
            if n % i == 0:
                is_prime = False
                break
            i += 1
        if is_prime:
            count += 1
    return count


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    print(count_primes(n))
