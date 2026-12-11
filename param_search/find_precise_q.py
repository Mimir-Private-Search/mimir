'''
find_precise_q.py

For each (n, q, sigma) tuple that already achieves LAMBDA_min security
(read from secureparams<LAMBDA_min>/*.json), find the cheapest parameter
set at the given embedding dimension l, precision rho, document count N
and cluster count C, and write it to results/<config>_precise/ as JSON.

Per tuple:
  1. Pick (r, B_RGSW, B_RLWE) at the tuple's q, pushing each B as far as
     the DFR budget allows.
  2. Binary search [q/2, q] for the smallest q satisfying DFR with those
     B's fixed, then walk up to the first prime q = 1 (mod 2n) that still
     satisfies DFR.
  3. Recompute every cost at that q and write the result.

Steps 1 and 2 used to be two scripts (param_search_rough_q.py feeding
find_precise_q.py through a folder of intermediate JSON files). The
intermediate results were never needed for anything but the next step, so
the search now runs in one pass; the shared mathematics lives in
search_core.py, which this script only wraps with CLI, printing and IO.

Security is read from the secureparams<LAMBDA_min> files, which already
carry the LAMBDA computed for each (n, q, sigma) tuple. That value is for
the tuple's own q, and q_precise <= q holds, so the security requirement
is still met at q_precise. Pass --exact-security to recompute it at
q_precise instead (needs sage / lattice-estimator, and is expensive).

Usage:
    sage -python -m param_search.find_precise_q --l 384 --rho 3
        [--lambda-min 128] [--N 3213835] [--c 1280] [--exact-security]
'''
import argparse
import json
import os
import shutil
from dataclasses import dataclass
from math import log2

from param_search.naming import config_dir_name
from param_search.search_core import (
    DEFAULT_DFR_LIMIT,
    DEFAULT_N_NUM_DOCS,
    Problem,
    costs_at_q,
    load_secure_tuples,
    precise_q,
    resolve_C,
    result_dict,
    result_filename,
    search_B_pair,
)
from utils import bits_to_readable


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FLAT_RESULTS_DIR = os.path.join(BASE_DIR, "results")


def _parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-min", type=int, default=128, dest="lambda_min")
    ap.add_argument("--N", type=int, default=DEFAULT_N_NUM_DOCS, dest="N")
    ap.add_argument("--l", type=int, required=True, dest="l")
    ap.add_argument("--rho", type=int, required=True, dest="rho")
    ap.add_argument("--c", type=int, default=None, dest="c")
    ap.add_argument("--dfr-limit", type=float, default=DEFAULT_DFR_LIMIT, dest="dfr_limit")
    ap.add_argument(
        "--exact-security", action="store_true", dest="exact_security",
        help="Recompute the security level at q_precise instead of reusing the "
             "one cached for the tuple's own q (needs sage, and is expensive)",
    )
    return ap.parse_args(argv)


@dataclass(frozen=True)
class Run:
    """Everything one invocation is configured with. Built in main() from the
    CLI, so importing this module has no side effects."""
    problem: Problem
    lambda_min: int
    c_fixed: object          # int, or None for C_sat per n
    exact_security: bool
    secure_params_dir: str
    organized_dir: str

    @classmethod
    def from_args(cls, args):
        config_name = config_dir_name(args.l, args.rho, args.c)
        return cls(
            problem=Problem(l=args.l, rho=args.rho, N=args.N, DFR_limit=args.dfr_limit),
            lambda_min=args.lambda_min,
            c_fixed=args.c,
            exact_security=args.exact_security,
            secure_params_dir=os.path.join(BASE_DIR, f"secureparams{args.lambda_min}"),
            organized_dir=os.path.join(FLAT_RESULTS_DIR, f"{config_name}_precise"),
        )


def set_filepath_result(security_level, n, q, sigma, b_ks, b_prime, l, rho, dfr):
    """Path in the flat results/ cache (no filesystem side effects; the
    directory is created where the file is written). The name encodes
    neither C nor N (see search_core.result_filename), so a cache hit is
    only trustworthy if its C_NUM_CLUSTERS and N_NUM_DOCS match this run's."""
    return os.path.join(FLAT_RESULTS_DIR, result_filename(
        security_level, n, q, sigma, b_ks, b_prime, l, rho, dfr))


def security_at(run, n, q, sigma, cached_LAMBDA):
    """LAMBDA for the final q. Imported lazily: lattice_estimator needs
    sage, and the cached path -- the default -- never touches it."""
    if not run.exact_security:
        return cached_LAMBDA
    from param_search.security_functions import get_security
    return get_security(n, q, sigma)


def process_tuple(run, tuple_):
    PROBLEM = run.problem
    n, q_rough, sigma = tuple_.n, tuple_.q, tuple_.sigma
    C = resolve_C(PROBLEM.N, n, run.c_fixed)

    print(f"\n--- n={n}, q=2^{int(log2(q_rough))}, sigma={sigma:.2f} ---")

    found = search_B_pair(PROBLEM, n, q_rough, sigma, C)
    if found is None:
        print(f"  No valid (r, B_RGSW, B_RLWE) found at any r -- skipping.")
        return
    r, pr_COMP_RING_MODULUS, B_BASE_DIGIT_PRIME, B_BASE_DIGIT_KS = found
    print(f"  C={C}, r={r}, B_RGSW={B_BASE_DIGIT_PRIME}, B_RLWE={B_BASE_DIGIT_KS}, "
          f"DFR_limit={PROBLEM.DFR_limit:.1e}")

    q_min, q_precise, primes_checked, rough_violates = precise_q(
        PROBLEM, n, q_rough, sigma, C, r, pr_COMP_RING_MODULUS,
        B_BASE_DIGIT_KS, B_BASE_DIGIT_PRIME
    )
    if rough_violates:
        print("  Warning: rough q itself does not satisfy DFR_limit; keeping rough q.")
    print(f"  Smallest q satisfying DFR (pre-prime): {q_min} (2^{log2(q_min):.2f})")
    print(f"  Found valid prime after checking {primes_checked} candidate prime(s).")
    print(f"  Precise prime q: {q_precise} (2^{log2(q_precise):.2f})")

    LAMBDA_final = security_at(run, n, q_precise, sigma, tuple_.LAMBDA)
    costs = costs_at_q(PROBLEM, n, q_precise, sigma, C, r, pr_COMP_RING_MODULUS,
                       B_BASE_DIGIT_KS, B_BASE_DIGIT_PRIME, LAMBDA_final)

    print(f"  DFR at q_precise: {costs['DFR']:.2e}")
    print(f"  B_RGSW reduced {B_BASE_DIGIT_PRIME} -> {costs['B_prime']}, "
          f"B_RLWE reduced {B_BASE_DIGIT_KS} -> {costs['B_ks']} (same d, same cost, lower DFR)")
    print(f"  offline_upload: {bits_to_readable(costs['offline_upload'])}, "
          f"offline_client_comp: {costs['offline_client']:.2e}, "
          f"offline_server_comp: {costs['offline_server']:.2e}")
    print(f"  online_upload: {bits_to_readable(costs['online_upload'])}, "
          f"online_download: {bits_to_readable(costs['online_download'])}")
    print(f"  online_client_comp: {costs['online_client']:.2e}, "
          f"online_server_comp: {costs['online_server']:.2e}")
    print(f"  Security: {LAMBDA_final:.2f} bits (target: {run.lambda_min})")

    if LAMBDA_final < run.lambda_min:
        print(f"  WARNING: security {LAMBDA_final:.2f} < LAMBDA_min {run.lambda_min}. "
              f"This parameter set does NOT meet the security target at q_precise.")

    # Use the reduced B values (from costs_at_q), not the ones the B search
    # settled on at q_rough, so the filename and stored data reflect the true
    # minimal B's for the achieved d_prime/d_ks at q_precise.
    B_BASE_DIGIT_KS_final = costs['B_ks']
    B_BASE_DIGIT_PRIME_final = costs['B_prime']

    result_filepath = set_filepath_result(
        LAMBDA_final, n, q_precise, sigma, B_BASE_DIGIT_KS_final, B_BASE_DIGIT_PRIME_final,
        PROBLEM.l, PROBLEM.rho, costs['DFR']
    )
    os.makedirs(run.organized_dir, exist_ok=True)
    organized_path = os.path.join(run.organized_dir, os.path.basename(result_filepath))

    # A flat-cache hit may belong to a different C/N than this run's (the
    # filename encodes neither) -- only trust it if it actually matches.
    if os.path.exists(result_filepath):
        with open(result_filepath, "r") as f:
            cached = json.load(f)
        if cached.get("C_NUM_CLUSTERS") == C and cached.get("N_NUM_DOCS") == PROBLEM.N:
            print(f"  Result file already exists, skipping write: {result_filepath}")
            if not os.path.exists(organized_path):
                shutil.copy(result_filepath, organized_path)
            return
        else:
            print(f"  Note: flat cache {result_filepath} was computed for C="
                  f"{cached.get('C_NUM_CLUSTERS')}, N={cached.get('N_NUM_DOCS')}; "
                  f"this run uses C={C}, N={PROBLEM.N}. Not reusing it -- "
                  f"writing this run's own data directly to the organized copy.")

    out_data = result_dict(
        PROBLEM, n, sigma, C, r, pr_COMP_RING_MODULUS, q_precise, costs,
        LAMBDA_final, run.lambda_min,
    )
    if not os.path.exists(result_filepath):
        # Never written before -- safe to populate the flat cache too.
        os.makedirs(FLAT_RESULTS_DIR, exist_ok=True)
        with open(result_filepath, "w") as f:
            json.dump(out_data, f, indent=4)

    with open(organized_path, "w") as f:
        json.dump(out_data, f, indent=4)

    print(f"  Wrote result")


def main(argv=None):
    run = Run.from_args(_parse_args(argv))
    PROBLEM = run.problem

    # Clear the organized folder before this run, so files left over from an
    # earlier era (e.g. a run with a since-changed secureparams<LAMBDA_min>/
    # set) can't silently persist alongside this run's output -- everything
    # in this folder afterward was produced by *this* invocation.
    shutil.rmtree(run.organized_dir, ignore_errors=True)
    os.makedirs(run.organized_dir, exist_ok=True)

    tuples = load_secure_tuples(run.secure_params_dir)
    print(f"Loaded {len(tuples)} (n, q, sigma) tuples from {run.secure_params_dir}")
    print(f"Config: l={PROBLEM.l}, rho={PROBLEM.rho}, N={PROBLEM.N}, "
          f"C={'C_sat (per n)' if run.c_fixed is None else run.c_fixed}, "
          f"DFR_limit={PROBLEM.DFR_limit:.1e}")

    for i, tuple_ in enumerate(tuples, start=1):
        print(f"\n[{i}/{len(tuples)}]", end="")
        process_tuple(run, tuple_)

    print("\nDone.")


if __name__ == "__main__":
    main()
