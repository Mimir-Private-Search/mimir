import math

import pytest
from sympy import isprime

from utils import (
    bits_to_readable,
    crt_decomposition,
    get_decomp_vector_length,
    get_dfr,
    get_p,
    log2_exact,
    num_decrypted_coeffs,
    prime_decomposition,
    q_in_bits,
    trivial_crt_decomposition,
)


# ---------------------------------------------------------------------------
# q_in_bits / log2_exact -- both exist specifically to dodge float log2
# rounding near powers of two, so the boundary cases are the point.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q, expected_bits", [
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 2),
    (5, 3),
    (2 ** 64, 64),
    (2 ** 64 - 1, 64),
    (2 ** 64 + 1, 65),
])
def test_q_in_bits(q, expected_bits):
    assert q_in_bits(q) == expected_bits


def test_q_in_bits_matches_ceil_log2_away_from_the_boundary():
    # Float log2 is fine except right at a power of two -- check it agrees
    # with q_in_bits everywhere else, over a decent range.
    for q in range(2, 5000):
        assert q_in_bits(q) == math.ceil(math.log2(q))


@pytest.mark.parametrize("n, expected", [(1, 0), (2, 1), (4, 2), (1024, 10), (2 ** 20, 20)])
def test_log2_exact(n, expected):
    assert log2_exact(n) == expected


def test_log2_exact_rejects_non_power_of_two():
    with pytest.raises(AssertionError):
        log2_exact(3)


# ---------------------------------------------------------------------------
# get_decomp_vector_length -- returns the smallest d with B**d > q. Checked
# against that definition directly rather than against a re-derived formula,
# so the test can't drift out of sync with a future change to the impl the
# same way a parallel formula could.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("B, q", [(2, 10), (2, 1024), (2, 1023), (10, 3), (3, 3), (5, 5), (2, 2 ** 40)])
def test_get_decomp_vector_length_matches_its_definition(B, q):
    d = get_decomp_vector_length(q, B)
    assert B ** d > q
    assert d == 0 or B ** (d - 1) <= q


def test_get_decomp_vector_length_non_increasing_in_B():
    # min_B_for_target_d (search_core.py) binary-searches B assuming
    # this monotonicity holds -- pin it down directly.
    q = 2 ** 40
    lengths = [get_decomp_vector_length(q, B) for B in [2, 4, 8, 16, 32, 64]]
    assert lengths == sorted(lengths, reverse=True)


# ---------------------------------------------------------------------------
# get_dfr
# ---------------------------------------------------------------------------

def test_get_dfr_increases_with_std():
    p, q, num_coeffs = 65537, 2 ** 40, 100
    smaller = get_dfr(p, q, 1e6, num_coeffs)
    larger = get_dfr(p, q, 2e6, num_coeffs)
    assert 0 < smaller < larger < 1


def test_get_dfr_decreases_with_q():
    p, std, num_coeffs = 65537, 1e6, 100
    at_smaller_q = get_dfr(p, 2 ** 40, std, num_coeffs)
    at_larger_q = get_dfr(p, 2 ** 42, std, num_coeffs)
    assert at_larger_q < at_smaller_q


def test_get_dfr_clamps_to_one():
    assert get_dfr(65537, 2 ** 40, 1e30, 100) == 1.0


# ---------------------------------------------------------------------------
# num_decrypted_coeffs / get_p -- direct formula checks.
# ---------------------------------------------------------------------------

def test_num_decrypted_coeffs():
    n, r, C, N_docs = 1024, 2, 100, 3213835
    expected = n * r * math.ceil(N_docs / (n * C))
    assert num_decrypted_coeffs(n, r, C, N_docs) == expected


def test_get_p():
    l, emb_prec = 192, 5
    assert get_p(l, emb_prec) == 2 * l * ((2 ** (emb_prec - 1)) ** 2) + 1


# ---------------------------------------------------------------------------
# bits_to_readable -- unit-boundary off-by-ones are the classic bug here.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits, expected", [
    (0, "0.00 B"),
    (8, "1 B"),
    (8 * 1023, "1023 B"),
    (8 * 1024, "1.00 KiB"),
    (8 * 1024 * 1024 - 8, "1024.00 KiB"),
    (8 * 1024 * 1024, "1.00 MiB"),
    (8 * 1024 * 1024 * 1024, "1.00 GiB"),
])
def test_bits_to_readable_unit_boundaries(bits, expected):
    assert bits_to_readable(bits) == expected


def test_bits_to_readable_rejects_negative():
    with pytest.raises(ValueError):
        bits_to_readable(-1)


# ---------------------------------------------------------------------------
# crt_decomposition / trivial_crt_decomposition / prime_decomposition
#
# crt_decomposition only guarantees pairwise-coprime moduli whose product
# covers q -- for length <= 3 (the "trivial" path) that's done with
# consecutive integers, not primes, so primality is only checked for the
# length > 3 (prime-search) path.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q, length", [
    (1_000_003, 1),
    (1_000_003, 2),
    (1_000_003, 3),
    (1_000_003, 5),
    (2 ** 64, 7),
])
def test_crt_decomposition_covers_q_with_pairwise_coprime_moduli(q, length):
    primes = crt_decomposition(q, length)
    assert len(primes) == length
    assert math.prod(primes) >= q
    for i in range(len(primes)):
        for j in range(i + 1, len(primes)):
            assert math.gcd(primes[i], primes[j]) == 1


@pytest.mark.parametrize("q, length", [(1_000_003, 5), (2 ** 64, 7), (2 ** 128, 10)])
def test_crt_decomposition_uses_actual_primes_past_length_three(q, length):
    for p in crt_decomposition(q, length):
        assert isprime(p)


def test_trivial_crt_decomposition_length_one_is_q_itself():
    assert trivial_crt_decomposition(1_000_003, 1) == [1_000_003]


def test_trivial_crt_decomposition_rejects_length_above_three():
    # Used to fall through and return None, which crt_decomposition's
    # length <= 3 guard happened to hide.
    with pytest.raises(ValueError):
        trivial_crt_decomposition(1_000_003, 4)


def test_prime_decomposition_covers_q_with_primes():
    q = 2 ** 64
    primes = prime_decomposition(q)
    assert math.prod(primes) >= q
    assert all(isprime(p) for p in primes)
    # Dropping the largest prime must no longer cover q -- otherwise the
    # list isn't minimal, which is the property search_core.py's
    # r_limit = len(prime_decomposition(...)) relies on.
    assert math.prod(primes[:-1]) < q


def test_prime_decomposition_rejects_q_below_two():
    with pytest.raises(ValueError):
        prime_decomposition(1)
