"""
search_core.py

The parameter search itself, as pure functions: no CLI, no module-level
globals, no file writing, no printing. Everything that varies per run is
passed in explicitly, so the same code can back a single-configuration
run (find_precise_q.py) and a sweep that evaluates thousands of cluster
counts in-process (find_best_c.py, sweep_N.py) without paying for a
subprocess, a result file or a spreadsheet per candidate.

The search, for one (n, q_rough, sigma) tuple that already achieves
LAMBDA_min security, at a fixed cluster count C:

  1. Pick (r, B_RGSW, B_RLWE) at q_rough -- search_B_pair(). For each r
     (smallest first, since smaller r gives better costs):
       a. Fix B_RLWE = B_MIN, and find the largest B_RGSW for which
          DFR < DFR_limit still holds. B_RGSW drives degree_RGSW, the only
          lever on online upload size and online client computation, so we
          push it as far as the DFR budget allows.
       b. Reduce B_RGSW to the smallest value giving the same d_prime it
          just achieved. Every cost formula depends on B_RGSW only through
          d_prime, never B_RGSW itself, so this doesn't change any cost --
          but it strictly lowers DFR (noise grows with B for fixed d),
          freeing up DFR budget for the next step.
       c. With B_RGSW fixed at that (reduced) maximum, find the largest
          B_RLWE for which DFR < DFR_limit still holds. This only affects
          degree_RLWE (offline costs / online server comp), so it's
          optimized second, using whatever budget (a) and (b) left behind.
       d. Same reduction applied to B_RLWE. No further step benefits from
          the freed budget, but it keeps the reported DFR honest.
     The first r for which (a) succeeds (i.e. DFR_limit is satisfiable
     even at B_RGSW = B_MIN) is used; we don't search further r once we
     have a hit, since smaller r is always cheaper when it's feasible.

  2. Shrink q -- precise_q(). Binary search [q_rough/2, q_rough] for the
     smallest integer q satisfying DFR with those B's fixed, then walk
     upward in steps of 2n for the first prime q = 1 (mod 2n) that still
     satisfies DFR.

  3. Recompute every cost at that q -- costs_at_q(), which re-reduces the
     B's first: q_precise is typically <= q_rough, so there can be more
     headroom than the reduction at q_rough already captured.

Imports nothing that needs sage, so sweeps can run under a plain Python
interpreter. Security levels are read from the secureparams<LAMBDA_min>/
files, which already carry the LAMBDA computed for each tuple.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from math import log2

from sympy import isprime

from cost_analysis.cost_functions import (
    offline_client_cost,
    offline_server_cost,
    offline_upload_size,
    online_client_cost,
    online_download_size,
    online_server_cost,
    online_upload_size,
)
from noise_analysis.noise_var_functions import ranking_computation_std
from utils import (
    bits_to_readable,
    crt_decomposition,
    get_decomp_vector_length,
    get_dfr,
    get_p,
    num_decrypted_coeffs,
    prime_decomposition,
    q_in_bits,
)

DEFAULT_DFR_LIMIT = 2 ** -40
DEFAULT_N_NUM_DOCS = 3213835  # MS MARCO
B_MIN = 2
MAX_PRIME_STEPS = 100000


@dataclass(frozen=True)
class Problem:
    """Everything a search needs that doesn't vary per candidate."""
    l: int            # embedding dimension
    rho: int          # embedding precision
    N: int            # number of documents
    DFR_limit: float = DEFAULT_DFR_LIMIT


@dataclass(frozen=True)
class SecureTuple:
    """One (n, q, sigma) tuple known to reach LAMBDA bits of security."""
    n: int
    q: int
    sigma: float
    LAMBDA: float


@dataclass(frozen=True)
class Candidate:
    """A fully-evaluated parameter set: the search's output for one
    SecureTuple at one C. costs holds what costs_at_q() returned."""
    tuple_: SecureTuple
    C: int
    r: int
    pr_COMP_RING_MODULUS: int
    B_prime_rough: int      # before re-reduction at q_precise
    B_ks_rough: int
    q_min: int              # smallest DFR-satisfying q, before the prime walk
    q: int                  # q_precise
    primes_checked: int
    rough_q_violates_dfr: bool
    costs: dict


# ---------------------------------------------------------------------------
# Quantities fixed by (l, rho) -- cached, since a sweep re-derives them for
# every single C otherwise, and prime_decomposition is not free.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def plaintext_modulus(l, rho):
    return get_p(l, rho)


@lru_cache(maxsize=None)
def r_limit(l, rho):
    return len(prime_decomposition(plaintext_modulus(l, rho)))


@lru_cache(maxsize=None)
def comp_ring_modulus(l, rho, r):
    return crt_decomposition(plaintext_modulus(l, rho), r)[-1]


def compute_C_sat(N: int, n: int) -> int:
    """Smallest C for which per_cluster_poly_count = ceil(N/(n*C)) reaches
    its floor of 1, i.e. C_sat = ceil(N/n).

    Past this point, download cost is flat while upload keeps growing
    linearly in C, so C_sat is a provable upper bound on the optimal C.
    """
    return (N + n - 1) // n


def resolve_C(N: int, n: int, c=None) -> int:
    """The cluster count to search at: the fixed one if given, else C_sat."""
    return c if c is not None else compute_C_sat(N, n)


def min_B_for_target_d(q: int, B_upper: int, d_target: int) -> int:
    """Smallest integer B in [2, B_upper] with get_decomp_vector_length(q, B)
    == d_target.

    get_decomp_vector_length(q, B) is non-increasing in B (more digits
    available per base position needs fewer positions to represent q), so
    this binary search is valid regardless of that function's internal
    rounding convention. It inverts get_decomp_vector_length directly
    rather than re-deriving an equivalent formula, so it can't drift out of
    sync with it.

    Used to reduce a B (B_RGSW or B_RLWE) that was found by maximizing
    communication/computation via d, down to the smallest B reproducing the
    exact same d -- identical cost (every cost formula depends on B only
    through d, never B directly), but strictly less DFR, since noise grows
    with B for fixed d.
    """
    lo, hi = 2, B_upper
    while lo < hi:
        mid = (lo + hi) // 2
        if get_decomp_vector_length(q, mid) == d_target:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------------------
# Loading the (n, q, sigma, LAMBDA) tuples to search over
# ---------------------------------------------------------------------------

def load_secure_tuples(directory, n=None):
    """Every (n, q, sigma, LAMBDA) tuple in secureparams<LAMBDA_min>/,
    sorted by filename so runs are reproducible. n, when given, keeps only
    tuples at that lattice dimension."""
    tuples = []
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(directory, filename), "r") as f:
            data = json.load(f)
        if n is not None and data["n"] != n:
            continue
        tuples.append(SecureTuple(
            n=data["n"],
            q=data["q_CIPHERTEXT_MODULUS"],
            sigma=data["sigma_STANDARD_DEV"],
            LAMBDA=data["LAMBDA"],
        ))
    return tuples


# ---------------------------------------------------------------------------
# Step 1: (r, B_RGSW, B_RLWE) at a fixed q
# ---------------------------------------------------------------------------

def dfr(problem, n, q, sigma, C, r, pr, b_ks, b_prime):
    std_ranking = ranking_computation_std(n, q, problem.l, C, sigma, problem.rho, b_ks, b_prime)
    num_coeffs = num_decrypted_coeffs(n, r, C, problem.N)
    return get_dfr(pr, q, std_ranking, num_coeffs)


def max_B(problem, n, q, sigma, C, r, pr, fixed_other, vary_is_prime):
    """Doubling + binary search for the largest integer B (starting at B_MIN)
    for which DFR < DFR_limit still holds. vary_is_prime selects whether the
    varying parameter is B_RGSW (True) or B_RLWE (False).
    Returns None if even B_MIN does not satisfy the DFR condition."""
    def dfr_at(b_varying):
        b_ks_ = b_varying if not vary_is_prime else fixed_other
        b_prime_ = b_varying if vary_is_prime else fixed_other
        return dfr(problem, n, q, sigma, C, r, pr, b_ks_, b_prime_)

    if dfr_at(B_MIN) >= problem.DFR_limit:
        return None

    lo = B_MIN
    hi = B_MIN
    while dfr_at(hi) < problem.DFR_limit:
        lo = hi
        hi *= 2

    # Now dfr_at(lo) < DFR_limit <= dfr_at(hi); binary search the boundary.
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if dfr_at(mid) < problem.DFR_limit:
            lo = mid
        else:
            hi = mid

    return lo


def search_B_pair(problem, n, q, sigma, C):
    """(r, pr_COMP_RING_MODULUS, B_RGSW, B_RLWE) for the smallest feasible r,
    or None when no r satisfies DFR_limit even at B_MIN. See this module's
    docstring for the phase order and why it is what it is."""
    for r in range(1, r_limit(problem.l, problem.rho) + 1):
        pr = comp_ring_modulus(problem.l, problem.rho, r)

        # Phase 1: maximize B_RGSW, B_RLWE fixed at B_MIN.
        b_prime = max_B(problem, n, q, sigma, C, r, pr,
                        fixed_other=B_MIN, vary_is_prime=True)
        if b_prime is None:
            # Even cheapest B values can't satisfy DFR at this r; try next r.
            continue

        # Reduce B_RGSW *before* phase 2, so phase 2 gets to maximize B_RLWE
        # against the tightest possible noise contribution from B_RGSW, not
        # the inflated one phase 1 happened to land on.
        b_prime = min_B_for_target_d(q, b_prime, get_decomp_vector_length(q, b_prime))

        # Phase 2: B_RGSW fixed at its (reduced) max, maximize B_RLWE.
        b_ks = max_B(problem, n, q, sigma, C, r, pr,
                     fixed_other=b_prime, vary_is_prime=False)
        # Phase 1 already guaranteed B_MIN works for B_RLWE, so this should
        # never be None, but guard just in case of numerical edge cases.
        if b_ks is None:
            b_ks = B_MIN

        b_ks = min_B_for_target_d(q, b_ks, get_decomp_vector_length(q, b_ks))

        return r, pr, b_prime, b_ks

    return None


# ---------------------------------------------------------------------------
# Step 2: the smallest prime q those B's still support
# ---------------------------------------------------------------------------

def smallest_valid_q(problem, n, q_rough, sigma, C, r, pr, b_ks, b_prime):
    """(q, rough_q_violates_dfr): binary search in [q_rough // 2, q_rough]
    for the smallest integer q where DFR < DFR_limit. Returns q_rough itself
    when even that violates DFR_limit -- the caller decides what to say
    about it."""
    lo = q_rough // 2
    hi = q_rough

    if dfr(problem, n, hi, sigma, C, r, pr, b_ks, b_prime) >= problem.DFR_limit:
        return hi, True

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if dfr(problem, n, mid, sigma, C, r, pr, b_ks, b_prime) < problem.DFR_limit:
            hi = mid
        else:
            lo = mid

    return hi, False


def first_valid_prime_q(problem, n, q_start, sigma, C, r, pr, b_ks, b_prime):
    """(q, primes_checked): starting from q_start, search upward (in steps of
    2n to maintain q = 1 (mod 2n)) for the smallest prime satisfying both the
    congruence and DFR < DFR_limit. Bounded, so a parameter set that can never
    satisfy DFR at any q (e.g. a C mismatch between the B search and this one)
    fails loudly instead of spinning forever."""
    step = 2 * n
    remainder = q_start % step
    if remainder == 1:
        q_candidate = q_start
    else:
        q_candidate = q_start + (step - remainder + 1) % step

    tried = 0
    steps = 0
    while steps < MAX_PRIME_STEPS:
        if isprime(q_candidate):
            tried += 1
            if dfr(problem, n, q_candidate, sigma, C, r, pr, b_ks, b_prime) < problem.DFR_limit:
                return q_candidate, tried
        q_candidate += step
        steps += 1

    raise RuntimeError(
        f"No prime q = 1 (mod {step}) with DFR < {problem.DFR_limit:.1e} found within "
        f"{MAX_PRIME_STEPS} steps of {q_start}."
    )


def precise_q(problem, n, q_rough, sigma, C, r, pr, b_ks, b_prime):
    """(q_min, q_precise, primes_checked, rough_q_violates_dfr) -- steps 2
    and 3 of the module docstring, with the invariant that shrinking q can
    only help security asserted rather than assumed."""
    q_min, rough_violates = smallest_valid_q(
        problem, n, q_rough, sigma, C, r, pr, b_ks, b_prime)
    q, primes_checked = first_valid_prime_q(
        problem, n, q_min, sigma, C, r, pr, b_ks, b_prime)

    # first_valid_prime_q walks upward from q_min in steps of 2n and is only
    # bounded by MAX_PRIME_STEPS, not by q_rough -- so a run of primes failing
    # the DFR check right around the boundary could in principle push q past
    # q_rough. Assert it here rather than silently trusting it: security
    # generally gets worse as q grows, so a q > q_rough would need a fresh
    # security check at that q, not an assumption of "at least as secure as
    # q_rough".
    assert q <= q_rough, (
        f"q_precise ({q}) exceeded q_rough ({q_rough}) for n={n}, sigma={sigma} -- "
        f"the 'security can only improve' assumption no longer holds."
    )

    return q_min, q, primes_checked, rough_violates


# ---------------------------------------------------------------------------
# Step 3: every cost at the final q
# ---------------------------------------------------------------------------

def costs_at_q(problem, n, q, sigma, C, r, pr, b_ks, b_prime, LAMBDA):
    """Every cost, DFR and derived quantity at q, with the B's first reduced
    to the smallest values reproducing the same d_prime/d_ks at q -- same
    cost (every cost formula depends on B only through d), strictly lower
    (truer) DFR."""
    d_prime = get_decomp_vector_length(q, b_prime)
    d_ks = get_decomp_vector_length(q, b_ks)

    b_prime = min_B_for_target_d(q, b_prime, d_prime)
    b_ks = min_B_for_target_d(q, b_ks, d_ks)

    std = ranking_computation_std(n, q, problem.l, C, sigma, problem.rho, b_ks, b_prime)
    num_coeffs = num_decrypted_coeffs(n, r, C, problem.N)
    DFR = get_dfr(pr, q, std, num_coeffs)

    return {
        'd_prime': d_prime, 'd_ks': d_ks, 'C': C, 'DFR': DFR, 'std_ranking': std,
        'B_ks': b_ks, 'B_prime': b_prime,
        'offline_upload': offline_upload_size(n, q, d_ks, d_prime, LAMBDA),
        'offline_client': offline_client_cost(n, d_ks, d_prime),
        'offline_server': offline_server_cost(n, problem.N, C, r, problem.l),
        'online_upload': online_upload_size(q, LAMBDA, C, problem.l, d_prime, r),
        'online_download': online_download_size(n, q, problem.N, C, r),
        'online_client': online_client_cost(n, problem.N, C, problem.l, d_prime, r),
        'online_server': online_server_cost(n, problem.N, C, problem.l, d_ks, d_prime, r),
    }


def result_filename(LAMBDA, n, q, sigma, b_ks, b_prime, l, rho, dfr):
    """The parameter set's file name. Note what it does *not* encode: C and
    N. Two runs with different --c or --N can land on the same B's and q and
    so collide on this name, which is why callers that keep several C's
    worth of results side by side prefix it with the cluster count."""
    return (
        f"lambda={LAMBDA:.2f}_n={n}_q={q}_q_in_bits={q_in_bits(q)}_"
        f"sigma={sigma:.2f}_bks={b_ks}_bprime={b_prime}_l={l}_rho={rho}_dfr={dfr:.1e}.json"
    )


def result_dict(problem, n, sigma, C, r, pr, q, costs, LAMBDA, LAMBDA_min):
    """The parameter set as it is stored on disk. Sizes are human-readable
    strings (bits_to_readable), computation counts and std/DFR are
    scientific-notation strings; everything else is a plain number."""
    return {
        'B_BASE_DIGIT_KS': costs['B_ks'],
        'B_BASE_DIGIT_PRIME': costs['B_prime'],
        'C_NUM_CLUSTERS': C,
        'd_DECOMP_VEC_LEN_KS': costs['d_ks'],
        'd_DECOMP_VEC_LEN_PRIME': costs['d_prime'],
        'DFR': f"{costs['DFR']:.1e}",
        'DFR_limit': f"{problem.DFR_limit:.1e}",
        'EMBEDDING_PRECISION': problem.rho,
        'l_EMBEDDING_DIM': problem.l,
        'LAMBDA': LAMBDA,
        'LAMBDA_min': LAMBDA_min,
        'n_LATTICE_DIMENSION': n,
        'N_NUM_DOCS': problem.N,
        'offline_client_comp': f"{costs['offline_client']:.1e}",
        'offline_server_comp': f"{costs['offline_server']:.1e}",
        'offline_upload': bits_to_readable(costs['offline_upload']),
        'online_client_comp': f"{costs['online_client']:.1e}",
        'online_server_comp': f"{costs['online_server']:.1e}",
        'online_upload_size': bits_to_readable(costs['online_upload']),
        'online_download_size': bits_to_readable(costs['online_download']),
        'PLAINTEXT_MODULUS': plaintext_modulus(problem.l, problem.rho),
        'pr_COMP_RING_MODULUS': pr,
        'q_CIPHERTEXT_MODULUS': q,
        'q_log2': f"2^{int(log2(q))}",
        'r_NUM_COMP_RINGS': r,
        'result_type': 'precise',
        'sigma_STANDARD_DEV': sigma,
        'std_ranking': f"{costs['std_ranking']:.1e}",
    }


def candidate_result_dict(problem, candidate, LAMBDA_min):
    """result_dict() for a Candidate, using the security level cached for
    its (n, q, sigma) tuple."""
    return result_dict(
        problem, candidate.tuple_.n, candidate.tuple_.sigma, candidate.C,
        candidate.r, candidate.pr_COMP_RING_MODULUS, candidate.q,
        candidate.costs, candidate.tuple_.LAMBDA, LAMBDA_min,
    )


def online_total_comm_bits(costs):
    """Online upload + download, the quantity the cluster-count sweeps
    minimize and the pipeline selects on."""
    return costs['online_upload'] + costs['online_download']


# ---------------------------------------------------------------------------
# The whole search, and picking a winner
# ---------------------------------------------------------------------------

def search_candidate(problem, tuple_, C):
    """All three steps for one tuple at one C, or None when no (r, B_RGSW,
    B_RLWE) satisfies DFR_limit at any r."""
    found = search_B_pair(problem, tuple_.n, tuple_.q, tuple_.sigma, C)
    if found is None:
        return None
    r, pr, b_prime, b_ks = found

    q_min, q, primes_checked, rough_violates = precise_q(
        problem, tuple_.n, tuple_.q, tuple_.sigma, C, r, pr, b_ks, b_prime)

    costs = costs_at_q(problem, tuple_.n, q, tuple_.sigma, C, r, pr,
                       b_ks, b_prime, tuple_.LAMBDA)

    return Candidate(
        tuple_=tuple_, C=C, r=r, pr_COMP_RING_MODULUS=pr,
        B_prime_rough=b_prime, B_ks_rough=b_ks,
        q_min=q_min, q=q, primes_checked=primes_checked,
        rough_q_violates_dfr=rough_violates, costs=costs,
    )


def best_candidate(problem, tuples, C, max_q_bits=None):
    """The candidate with the smallest online upload + download at this C,
    tie-broken by smallest online client computation -- the same rule
    run_pipeline's select_best applies to a folder of results.

    max_q_bits, when given, drops candidates whose final q needs more than
    that many bits (q >= 2 ** max_q_bits). It is applied to q_precise, not
    q_rough: q_precise <= q_rough, so a tuple whose rough q is too large can
    still produce an acceptable one.

    Returns None when no tuple yields a candidate passing the filters."""
    best = None
    for tuple_ in tuples:
        candidate = search_candidate(problem, tuple_, C)
        if candidate is None:
            continue
        if max_q_bits is not None and candidate.q >= 2 ** max_q_bits:
            continue
        key = (online_total_comm_bits(candidate.costs), candidate.costs['online_client'])
        if best is None or key < best[0]:
            best = (key, candidate)
    return None if best is None else best[1]
