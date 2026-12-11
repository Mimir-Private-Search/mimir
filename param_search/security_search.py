'''
security_search.py

Iterates over a range of n and q values to find the minimum sigma that
achieves LAMBDA_min security, and writes each (n, q, sigma, LAMBDA) it
finds to secureparams<LAMBDA_min>/ -- the input the rest of the parameter
search reads.

Sigma is searched in steps of 0.1 (a doubling phase to bracket the target,
then a binary search inside the bracket), and each q reuses the previous
q's sigma as its starting point: security falls as q grows at fixed sigma,
so the answer never decreases along the q list.

Runs under sage -python: LWE.estimate is the expensive part, and results
are cached in security_levels/, so re-running is cheap.

Usage:
    sage -python -m param_search.security_search
    sage -python -m param_search.security_search --lambda-min 128
        --n-values 2048,4096 --q-bits 53,64
'''
import argparse
import os

from param_search.security_functions import (
    get_security,
    set_filepath_security,
    write_security_level_file,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_LAMBDA_MIN = 128
DEFAULT_SIGMA_MIN = 3.2
DEFAULT_N_VALUES = [2 ** i for i in range(11, 13)]      # 2048, 4096
DEFAULT_Q_BITS = (53, 65)                                # q = 2**53 .. 2**64
SIGMA_STEP = 10                                          # search sigma in 1/10ths


def min_sigma_for_security(n, q, starting_sigma, lambda_min, sigma_min):
    '''Smallest sigma (to one decimal place) at or above sigma_min for which
    (n, q, sigma) reaches lambda_min bits. Returns (sigma, had_to_search),
    where had_to_search says whether starting_sigma was already enough.'''
    if get_security(n, q, starting_sigma) >= lambda_min:
        return starting_sigma, False

    hi = starting_sigma
    while get_security(n, q, hi) < lambda_min:
        hi *= 2
    lo = max(sigma_min, hi / 2)

    lo_i = int(round(lo * SIGMA_STEP))
    hi_i = int(round(hi * SIGMA_STEP))
    while lo_i < hi_i:
        mid_i = (lo_i + hi_i) // 2
        if get_security(n, q, mid_i / SIGMA_STEP) >= lambda_min:
            hi_i = mid_i
        else:
            lo_i = mid_i + 1

    return hi_i / SIGMA_STEP, True


def run(n_values, q_values, lambda_min, sigma_min, out_dir):
    for n in n_values:
        sigma = None
        found_below = False

        for q in q_values:
            print(f"n: {n}, q: {q}")
            if sigma is None:
                starting_sigma = sigma_min
            elif found_below:
                starting_sigma = sigma * 2
            else:
                starting_sigma = sigma

            sigma, searched = min_sigma_for_security(
                n, q, starting_sigma, lambda_min, sigma_min)
            found_below = found_below or searched  # never flips back

            lam = get_security(n, q, sigma)
            filepath = set_filepath_security(n, q, sigma, directory=out_dir)
            write_security_level_file(filepath, lam, n, q, sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-min", type=int, default=DEFAULT_LAMBDA_MIN, dest="lambda_min")
    ap.add_argument(
        "--sigma-min", type=float, default=DEFAULT_SIGMA_MIN, dest="sigma_min",
        help=f"Smallest sigma considered (default {DEFAULT_SIGMA_MIN})",
    )
    ap.add_argument(
        "--n-values", type=str, default=None, dest="n_values",
        help="Comma-separated lattice dimensions (default: "
             + ",".join(str(n) for n in DEFAULT_N_VALUES) + ")",
    )
    ap.add_argument(
        "--q-bits", type=str, default=None, dest="q_bits",
        help=f"Inclusive-exclusive bit range for q as 'lo,hi' (default "
             f"{DEFAULT_Q_BITS[0]},{DEFAULT_Q_BITS[1]}, i.e. 2**{DEFAULT_Q_BITS[0]} "
             f"up to 2**{DEFAULT_Q_BITS[1] - 1})",
    )
    ap.add_argument(
        "--out-dir", type=str, default=None, dest="out_dir",
        help="Where to write the results (default: secureparams<LAMBDA_min>/)",
    )
    args = ap.parse_args()

    n_values = (
        [int(x) for x in args.n_values.split(",")]
        if args.n_values is not None
        else DEFAULT_N_VALUES
    )
    if args.q_bits is not None:
        lo, hi = (int(x) for x in args.q_bits.split(","))
    else:
        lo, hi = DEFAULT_Q_BITS
    q_values = [2 ** i for i in range(lo, hi)]

    out_dir = args.out_dir or os.path.join(BASE_DIR, f"secureparams{args.lambda_min}")

    print(f"LAMBDA_min={args.lambda_min}, sigma_min={args.sigma_min}, "
          f"{len(n_values)} n value(s), {len(q_values)} q value(s)")
    print(f"Writing to {out_dir}\n")

    run(n_values, q_values, args.lambda_min, args.sigma_min, out_dir)


if __name__ == "__main__":
    main()
