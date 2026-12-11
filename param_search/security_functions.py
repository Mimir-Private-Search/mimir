import json, os
from math import log2, inf

from lattice_estimator.estimator import LWE
from lattice_estimator.estimator.nd import DiscreteGaussian, Ternary

from utils import q_in_bits, get_decomp_vector_length


def compute_C_sat(N: int, n: int) -> int:
    """Smallest C for which per_cluster_poly_count = ceil(N/(n*C)) reaches
    its floor of 1, i.e. C_sat = ceil(N/n).

    Past this point, download cost is flat while upload keeps growing
    linearly in C, so C_sat is a provable upper bound on the optimal C.
    Empirically it also tends to *be* the optimum: it's the cheapest point
    that reaches the download floor, since going any lower pays a sharp,
    discrete jump in download to save only a marginal sliver of upload.
    """
    return (N + n - 1) // n


def min_B_for_target_d(q: int, B_upper: int, d_target: int) -> int:
    """Smallest integer B in [2, B_upper] with get_decomp_vector_length(q, B)
    == d_target.

    get_decomp_vector_length(q, B) is non-increasing in B (more digits
    available per base position needs fewer positions to represent q), so
    this binary search is valid regardless of that function's internal
    rounding convention. It inverts get_decomp_vector_length directly
    rather than re-deriving an equivalent formula, so it can't drift out of
    sync with it.

    Used to reduce a B (B_BASE_DIGIT_PRIME or B_BASE_DIGIT_KS) that was
    found by maximizing communication/computation via d, down to the
    smallest B reproducing the exact same d -- identical cost (every cost
    formula depends on B only through d, never B directly), but strictly
    less DFR, since noise grows with B for fixed d.
    """
    lo, hi = 2, B_upper
    while lo < hi:
        mid = (lo + hi) // 2
        if get_decomp_vector_length(q, mid) == d_target:
            hi = mid
        else:
            lo = mid + 1
    return lo

def compute_security(n: int, q: int, sigma: float) -> float:
    params = LWE.Parameters(
        n=n, 
        q=q, 
        Xs=Ternary, 
        Xe=DiscreteGaussian(sigma), 
        m=+inf
    )
    result = LWE.estimate(params)
    
    values = []
    for attack in result.values():
        if "rop" in attack:
            values.append(float(attack["rop"]))

    if not values:
        raise RuntimeError(
            f"lattice-estimator returned no attack with a 'rop' cost for "
            f"n={n}, q={q}, sigma={sigma}; cannot derive a security level."
        )
    return log2(min(values))

def get_security(n: int, q: int, sigma: float) -> float:
    filepath = set_filepath_security(n, q, sigma)
    # print(f"Looking for the file {filepath} to get the security level...")
        
    if os.path.exists(filepath):
        LAMBDA = read_from_security_file(filepath)
    else:
        LAMBDA = compute_security(n, q, sigma)
        write_security_level_file(filepath, LAMBDA, n, q, sigma)
        
    return LAMBDA

def read_from_security_file(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
        
    return data["LAMBDA"]

def set_filepath_security(n: int, q: int, sigma: float, directory: str = None) -> str:
    """Path of the (n, q, sigma) security-level file. directory defaults to
    the security_levels/ cache; pass one explicitly to write the same file
    elsewhere (e.g. secureparams<LAMBDA_min>/) instead of rewriting the
    returned path by hand."""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    security_dir = directory or os.path.join(BASE_DIR, "security_levels")
    filename = f"n={n}_q={q}_q_in_bits={q_in_bits(q)}_sigma={sigma:.2f}.json"

    return os.path.join(security_dir, filename)

def write_security_level_file(filepath: str, security_level: float, n: int, q: int, sigma: float):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        data = {
            'LAMBDA': security_level,
            'n': n,
            'q_CIPHERTEXT_MODULUS': q,
            'sigma_STANDARD_DEV': sigma
        }
        json.dump(data, f, indent=4)