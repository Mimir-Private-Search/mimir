import pytest

from noise_analysis.noise_var_functions import (
    decomp_var,
    lwe_to_rlwe_var,
    ranking_computation_std,
    std_bound,
)

# (n, q, l, C, sigma, emb_prec, B_ks, B_prime) tuples drawn from real
# secureparams128/*.json (n, q, sigma) entries plus representative l/C/rho/B
# choices, so these exercise the same magnitude of numbers the actual
# parameter search does instead of arbitrary toy values.
REALISTIC_CASES = [
    dict(n=1024, q=67108864, l=192, C=4, sigma=3.2, emb_prec=5, B_ks=2, B_prime=2),
    dict(n=1024, q=67108864, l=384, C=100, sigma=3.2, emb_prec=3, B_ks=4, B_prime=8),
    dict(n=2048, q=18014398509481984, l=192, C=1280, sigma=5.2, emb_prec=5, B_ks=2, B_prime=16),
]


@pytest.mark.parametrize("case", REALISTIC_CASES)
def test_ranking_computation_std_within_its_own_bound(case):
    # std_bound() is documented (see param_search_rough_q.py's search loop)
    # as an upper bound on the actual computed noise std -- pin that
    # relationship down directly, since it's exactly the kind of thing a
    # refactor could silently break.
    std = ranking_computation_std(
        case["n"], case["q"], case["l"], case["C"], case["sigma"],
        case["emb_prec"], case["B_ks"], case["B_prime"],
    )
    bound = std_bound(
        case["n"], case["q"], case["l"], case["C"], case["sigma"],
        case["emb_prec"], case["B_ks"], case["B_prime"],
    )
    assert 0 < std <= bound


def test_decomp_var_increases_with_var():
    n, q, B = 1024, 2 ** 40, 4
    small = decomp_var(n, q, 1.0, B)
    large = decomp_var(n, q, 100.0, B)
    assert large > small


def test_decomp_var_increases_with_B():
    n, q, var = 1024, 2 ** 40, 1.0
    small = decomp_var(n, q, var, 2)
    large = decomp_var(n, q, var, 64)
    assert large > small


def test_lwe_to_rlwe_var_increases_with_var_init():
    n, q, B = 1024, 2 ** 40, 4
    small = lwe_to_rlwe_var(n, q, 1.0, B)
    large = lwe_to_rlwe_var(n, q, 100.0, B)
    assert large > small


def test_lwe_to_rlwe_var_is_at_least_var_init():
    # lwe_to_rlwe_var = var_init + (a non-negative correction term), so it
    # can never come out smaller than what went in.
    n, q, B, var_init = 1024, 2 ** 40, 4, 3.2 ** 2
    assert lwe_to_rlwe_var(n, q, var_init, B) >= var_init

