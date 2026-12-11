import math

import pytest

from cost_analysis.cost_functions import (
    decrypt_cost,
    lwe_prime_to_rgsw_cost,
    lwe_to_rlwe_cost,
    ntt_cost,
    online_download_size,
    online_upload_size,
    per_cluster_poly_count,
    quemb_enc_size,
    rlwe_poly_size,
    seed_size,
    unitvec_enc_size,
)


# ---------------------------------------------------------------------------
# lwe_to_rlwe_cost / lwe_prime_to_rgsw_cost are written as an integer
# rearrangement of a float formula (see their comments: "rearranged to
# avoid float division"), guarded only by a runtime assert that the
# rearranged numerator is even. Cross-check the rearrangement against the
# original float formula directly, rather than trusting the assert to
# never miss a case.
# ---------------------------------------------------------------------------

def _lwe_to_rlwe_cost_float(n, d):
    return n * math.log2(n) * (((d + 1) / 2) * math.log2(n) + 2 * d)


def _lwe_prime_to_rgsw_cost_float(n, d, delta):
    second_term = delta * n * (((delta + 1) / 2) * math.log2(n) + 2 * delta)
    return delta * lwe_to_rlwe_cost(n, d) + second_term


@pytest.mark.parametrize("n", [2, 4, 8, 16, 1024, 4096])
@pytest.mark.parametrize("d", [1, 2, 3, 10])
def test_lwe_to_rlwe_cost_matches_unrearranged_float_formula(n, d):
    assert lwe_to_rlwe_cost(n, d) == pytest.approx(_lwe_to_rlwe_cost_float(n, d))


@pytest.mark.parametrize("n", [2, 8, 1024, 4096])
@pytest.mark.parametrize("d, delta", [(1, 1), (3, 2), (10, 5)])
def test_lwe_prime_to_rgsw_cost_matches_unrearranged_float_formula(n, d, delta):
    assert lwe_prime_to_rgsw_cost(n, d, delta) == pytest.approx(
        _lwe_prime_to_rgsw_cost_float(n, d, delta)
    )


# ---------------------------------------------------------------------------
# Straightforward formula checks -- cheap regression tests against a typo'd
# operator or swapped argument.
# ---------------------------------------------------------------------------

def test_ntt_cost():
    n = 1024
    assert ntt_cost(n) == (n // 2) * 10  # log2(1024) == 10


def test_per_cluster_poly_count():
    n, N, C = 1024, 3213835, 100
    assert per_cluster_poly_count(n, N, C) == math.ceil(N / (n * C))


def test_rlwe_poly_size():
    n, q = 1024, 2 ** 40
    assert rlwe_poly_size(n, q) == n * 40


def test_seed_size_rounds_up():
    assert seed_size(127.3) == 128


def test_quemb_enc_size():
    q, l, r = 2 ** 40, 192, 2
    assert quemb_enc_size(q, l, r) == l * r * 40


def test_unitvec_enc_size():
    q, C, delta = 2 ** 40, 100, 3
    assert unitvec_enc_size(q, C, delta) == C * delta * 40


def test_decrypt_cost():
    n, N, C, r = 1024, 3213835, 100, 2
    assert decrypt_cost(n, N, C, r) == r * per_cluster_poly_count(n, N, C) * n


def test_online_download_size():
    n, q, N, C, r = 1024, 2 ** 40, 3213835, 100, 2
    assert online_download_size(n, q, N, C, r) == (
        2 * r * per_cluster_poly_count(n, N, C) * rlwe_poly_size(n, q)
    )


# ---------------------------------------------------------------------------
# Sanity/monotonicity: communication should grow with the knobs that make
# the scheme "bigger", holding everything else fixed. Catches an
# accidentally-inverted comparison or a dropped factor without needing to
# hand-derive the exact expected number.
# ---------------------------------------------------------------------------

def test_online_upload_size_grows_with_C():
    q, security_level, l, delta, r = 2 ** 40, 128.0, 192, 4, 2
    small = online_upload_size(q, security_level, 10, l, delta, r)
    large = online_upload_size(q, security_level, 100, l, delta, r)
    assert large > small


def test_online_download_size_grows_with_N():
    n, q, C, r = 1024, 2 ** 40, 100, 2
    small = online_download_size(n, q, 1_000, C, r)
    large = online_download_size(n, q, 1_000_000, C, r)
    assert large >= small
