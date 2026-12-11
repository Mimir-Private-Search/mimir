"""
sweep_N.py

For each database size N, finds the cluster count C minimizing online
communication (upload + download) and prints the resulting (N, best C,
cost) table -- the data behind the communication-cost-vs-database-size
plot. Pass --c to pin the cluster count instead and just evaluate that
one C at every N.

This is find_best_c.py's search repeated across a list of database sizes;
for one N, with more detail on the winning parameter set, use that script
directly.

Search strategy per N
---------------------
The optimal C is bounded above by C_sat = ceil(N / n), the smallest C at
which the per-cluster download count ceil(N/(n*C)) reaches its floor of 1:
past that point download cost is flat while upload keeps growing in C, so
no C > C_sat can be optimal. n is the lattice dimension, either 2048 or
4096; without --n, C_sat is computed with the smaller (2048), since that
gives the larger bound and so cannot cut off the optimum for whichever n
wins.

Within [1, C_sat] there is no reliable closed form for the optimum -- C
feeds into the DFR budget, which sets the feasible B_prime, which sets
d_prime, which appears in the upload cost multiplied by C again. So this
searches directly:

  * C_sat <= EXHAUSTIVE_MAX: every C in [1, C_sat]. Exact.
  * otherwise: log-spaced points across [1, C_sat], so resolution is
    comparable in percentage terms at every scale. Approximate -- the
    true optimum may fall between sampled points. The search is cheap
    enough that raising --exhaustive-max is realistic: MS MARCO's full
    1570-point range takes about a minute.

Everything runs in this process -- no subprocesses, no result files, no
spreadsheets, no plots, since the sweep only keeps one number per C.
Runs under a plain Python interpreter; nothing here needs sage.

Usage:
    python -m param_search.sweep_N --l 384 --rho 3
    python -m param_search.sweep_N --l 384 --rho 3 --n-values 100,1000
    python -m param_search.sweep_N --l 384 --rho 3 --n 2048 --q-62bit
    python -m param_search.sweep_N --l 384 --rho 3 --c 1280
"""

import argparse
import math
import os

from param_search.find_best_c import (
    DEFAULT_UNIT,
    N_LATTICE_CHOICES,
    N_LATTICE_MIN,
    OUTPUT_UNITS,
    Q_BITS_LIMIT,
)
from param_search.search_core import (
    DEFAULT_DFR_LIMIT,
    Problem,
    best_candidate,
    compute_C_sat,
    load_secure_tuples,
    online_total_comm_bits,
)
from utils import bits_to_unit, q_in_bits

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database sizes: powers of ten, plus the two real corpora used in the
# paper's comparisons (MS MARCO, and C4 as used by Tiptoe).
DEFAULT_N_VALUES = [
    100,
    1000,
    10000,
    100000,
    1000000,
    3213835,      # MS MARCO
    10000000,
    100000000,    # also SIFT
    364000000,    # C4
    1000000000,
]

N_LABELS = {
    3213835: "MS MARCO",
    100000000: "SIFT",
    364000000: "C4",
}

EXHAUSTIVE_MAX = 2000     # search [1, C_sat] exhaustively at or below this
DEFAULT_MAX_TRIALS = 300  # log-spaced sample count above it


def build_c_grid(N, n_lattice=None, exhaustive_max=EXHAUSTIVE_MAX,
                 max_trials=DEFAULT_MAX_TRIALS):
    """(C values to try for this N, whether that's exhaustive): [1, C_sat]
    in full when that's small enough, otherwise log-spaced across the same
    range.

    Log spacing is rounded to integers and de-duplicated, so the result
    can be shorter than max_trials -- consecutive samples collide at the
    low end of a wide range.
    """
    c_sat = compute_C_sat(N, n_lattice or N_LATTICE_MIN)

    if c_sat <= exhaustive_max:
        return list(range(1, c_sat + 1)), True

    points = []
    for i in range(max_trials):
        frac = i / (max_trials - 1)
        points.append(round(1 * (c_sat / 1) ** frac))

    seen = set()
    grid = []
    for value in points:
        if value not in seen:
            seen.add(value)
            grid.append(value)
    return grid, False


def format_n(N):
    """'10^6', or the corpus name where one applies."""
    if N in N_LABELS:
        return N_LABELS[N]
    exponent = round(math.log10(N))
    if 10 ** exponent == N:
        return f"10^{exponent}"
    return str(N)


def sweep_one_N(tuples, N, l, rho, dfr_limit, grid, max_q_bits):
    """(best_candidate, failures) for one database size, where failures
    counts the C values in the grid that produced no feasible parameter
    set. The grid can be sparse, so this walks it point by point rather
    than using find_best_c's contiguous sweep."""
    problem = Problem(l=l, rho=rho, N=N, DFR_limit=dfr_limit)

    best = None
    best_cost = None
    failures = 0
    for i, c in enumerate(grid, start=1):
        print(f"  [{i}/{len(grid)}] C={c} ...", end="\r", flush=True)

        candidate = best_candidate(problem, tuples, c, max_q_bits)
        if candidate is None:
            failures += 1
            continue

        cost = online_total_comm_bits(candidate.costs)
        if best_cost is None or cost < best_cost:
            best, best_cost = candidate, cost

    print(" " * 40, end="\r")  # clear the progress line
    return best, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-min", type=int, default=128, dest="lambda_min")
    ap.add_argument("--l", type=int, required=True, dest="l")
    ap.add_argument("--rho", type=int, required=True, dest="rho")
    ap.add_argument(
        "--n-values", type=str, default=None, dest="n_values",
        help="Comma-separated database sizes. Defaults to powers of ten "
             "from 1e2 to 1e9 plus MS MARCO and C4.",
    )
    ap.add_argument(
        "--c", type=int, default=None, dest="c",
        help="Pin the cluster count to this value at every N instead of "
             "searching for the best one",
    )
    ap.add_argument(
        "--n", type=int, choices=N_LATTICE_CHOICES, default=None, dest="n_lattice",
        help="Only consider parameter sets with this lattice dimension",
    )
    ap.add_argument(
        "--q-62bit", action="store_true", dest="q_62bit",
        help=f"Only consider parameter sets whose final q is below 2^{Q_BITS_LIMIT}",
    )
    ap.add_argument(
        "--unit", choices=OUTPUT_UNITS, default=DEFAULT_UNIT, dest="unit",
        help=f"Unit for the printed communication sizes (default {DEFAULT_UNIT})",
    )
    ap.add_argument("--dfr-limit", type=float, default=DEFAULT_DFR_LIMIT, dest="dfr_limit")
    ap.add_argument(
        "--max-trials", type=int, default=DEFAULT_MAX_TRIALS, dest="max_trials",
        help=f"Log-spaced samples per N when the range is too wide to search "
             f"exhaustively (default {DEFAULT_MAX_TRIALS}). Lower it to trade "
             f"resolution for runtime.",
    )
    ap.add_argument(
        "--exhaustive-max", type=int, default=EXHAUSTIVE_MAX, dest="exhaustive_max",
        help=f"Search [1, C_sat] exhaustively when C_sat is at most this "
             f"(default {EXHAUSTIVE_MAX}).",
    )
    args = ap.parse_args()

    n_values = (
        [int(float(x)) for x in args.n_values.split(",")]
        if args.n_values is not None
        else DEFAULT_N_VALUES
    )

    secure_params_dir = os.path.join(BASE_DIR, f"secureparams{args.lambda_min}")
    tuples = load_secure_tuples(secure_params_dir, n=args.n_lattice)
    if not tuples:
        raise SystemExit(
            f"No (n, q, sigma) tuples in {secure_params_dir}"
            + (f" with n={args.n_lattice}" if args.n_lattice is not None else "")
        )
    max_q_bits = Q_BITS_LIMIT if args.q_62bit else None

    if args.c is not None:
        grids = {N: ([args.c], True) for N in n_values}
    else:
        grids = {
            N: build_c_grid(N, args.n_lattice, args.exhaustive_max, args.max_trials)
            for N in n_values
        }
    total_trials = sum(len(grid) for grid, _ in grids.values())

    print(f"{len(tuples)} (n, q, sigma) tuple(s), "
          f"n={args.n_lattice if args.n_lattice is not None else 'any'}, "
          f"q {'< 2^' + str(Q_BITS_LIMIT) if args.q_62bit else 'unrestricted'}")
    print(f"Sweeping {len(n_values)} database sizes, {total_trials} "
          f"(N, C) pairs in total.\n")

    results = []
    for N in n_values:
        grid, exhaustive = grids[N]
        if args.c is not None:
            print(f"N = {format_n(N)} ({N}) -- C pinned to {args.c}")
        else:
            kind = "exhaustive" if exhaustive else "log-spaced"
            print(f"N = {format_n(N)} ({N}) -- {len(grid)} values of C, {kind}")

        best, failures = sweep_one_N(
            tuples, N, args.l, args.rho, args.dfr_limit, grid, max_q_bits)

        if best is None:
            print(f"  no feasible parameter set found ({failures}/{len(grid)} "
                  f"values of C failed)\n")
        else:
            if failures:
                print(f"  ({failures}/{len(grid)} values of C failed)")
            cost = bits_to_unit(online_total_comm_bits(best.costs), args.unit)
            print(f"  best: C = {best.C}, {cost:.2f} {args.unit} "
                  f"(n={best.tuple_.n}, q in {q_in_bits(best.q)} bits)\n")
        results.append((N, best, exhaustive))

    header = f"{'N':<14}{'C':>10}{f'online comm ({args.unit})':>22}{'n':>7}{'q bits':>8}{'search':>13}"
    print("=" * len(header))
    print(header)
    print("=" * len(header))
    for N, best, exhaustive in results:
        if args.c is not None:
            kind = "pinned C"
        else:
            kind = "exhaustive" if exhaustive else "log-spaced"
        if best is None:
            print(f"{format_n(N):<14}{'--':>10}{'infeasible':>22}{'--':>7}{'--':>8}{kind:>13}")
        else:
            cost = bits_to_unit(online_total_comm_bits(best.costs), args.unit)
            print(f"{format_n(N):<14}{best.C:>10}{cost:>22.2f}"
                  f"{best.tuple_.n:>7}{q_in_bits(best.q):>8}{kind:>13}")
    print("=" * len(header))

    print(f"\npgfplots coordinates (database size, online communication in {args.unit}):")
    for N, best, _ in results:
        if best is not None:
            cost = bits_to_unit(online_total_comm_bits(best.costs), args.unit)
            print(f"    ({N:>10}, {cost:>12.2f})")


if __name__ == "__main__":
    main()
