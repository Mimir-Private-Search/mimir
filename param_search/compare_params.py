"""
compare_params.py

Aggregates a folder of parameter-search JSON files (the
lambda=..._n=..._..._dfr=....json outputs of find_precise_q.py) into one
sortable table, and plots the communication-vs-computation trade-off
across runs with the Pareto frontier highlighted.

All sizes use binary prefixes (1 KiB = 1024 B, 1 MiB = 1024 KiB, ...).
The size fields (offline_upload, online_upload_size, online_download_size)
are stored in the JSON as human-readable strings with an auto-selected
unit; in the table they are converted to plain numbers in one chosen
unit (MiB by default, or KiB), with the unit appended to the column name.
Every other field is written exactly as stored in the JSON.

This script expects a sibling "results/" folder next to it, containing
one subfolder per parameter search (e.g. "l=192_rho=4_c=1280"). Just
pass the subfolder name:

    python3 compare_params.py l=192_rho=4_c=1280 [--unit KiB]

A direct/absolute path also works if your files live elsewhere:

    python3 compare_params.py /path/to/some/other/folder

Outputs are written into the same folder the JSON files were read from,
named after that folder unless --out is given:
    <out>.xlsx   -- the table; LAMBDA/comp fields/q/std_ranking/sizes are
                    real numbers with a true Excel number format
    <out>_tradeoff.png
"""

import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import pandas as pd

# Size unit -> factor in KiB.
SIZE_UNITS = {"B": 1 / 1024, "KiB": 1, "MiB": 1024, "GiB": 1024 * 1024}

# Units selectable for table/console output.
OUTPUT_UNITS = ["MiB", "KiB"]
DEFAULT_UNIT = "MiB"

# JSON fields holding a size string (as produced by utils.bits_to_readable).
SIZE_FIELDS = ["offline_upload", "online_upload_size", "online_download_size"]


def parse_size_kib(s):
    """'111.52 KiB' / '15.72 MiB' -> float KiB. None if unparseable."""
    if not isinstance(s, str):
        return None
    m = re.match(r"^\s*([\d.]+)\s*([A-Za-z]+)\s*$", s)
    if not m:
        return None
    value, unit = m.group(1), m.group(2)
    if unit not in SIZE_UNITS:
        return None
    return float(value) * SIZE_UNITS[unit]


def to_float(value):
    """Best-effort numeric read of a JSON field. Handles plain numbers,
    'x.xx UNIT' size strings (returned in KiB), and scientific-notation
    strings ('2.4e+11'). Returns None if not parseable."""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    kib = parse_size_kib(value)
    if kib is not None:
        return kib
    try:
        return float(value)
    except ValueError:
        return None


def kib_to_unit(value_kib, unit):
    if value_kib is None:
        return None
    return value_kib / SIZE_UNITS[unit]


def format_size(value_kib, unit):
    """KiB value -> 'x.xx <unit>' string."""
    return f"{kib_to_unit(value_kib, unit):.2f} {unit}"


def total_comm_column(unit):
    """Name of the derived online-total column for the given unit."""
    return f"online_total_comm_{unit}"


def total_online_comm_kib(data):
    """Sum of a single result dict's online_upload_size + online_download_size,
    in KiB. Same computation as the online_total_comm_<unit> column
    add_derived_columns() adds to a whole DataFrame, but for one JSON record
    at a time (used by the sweep scripts, which pick a single winner per run)."""
    upload_kib = to_float(data["online_upload_size"])
    download_kib = to_float(data["online_download_size"])
    return upload_kib + download_kib


def add_derived_columns(df, unit=DEFAULT_UNIT):
    """Adds columns computed from existing fields -- kept separate from
    the raw JSON fields so it's clear what's original vs. derived.
    Currently: online_total_comm_<unit> = online_upload_size +
    online_download_size, in the given unit (the two fields can be stored
    in different units, e.g. MiB vs KiB)."""
    df = df.copy()
    needed = {"online_upload_size", "online_download_size"}
    if needed.issubset(df.columns):
        upload_kib = df["online_upload_size"].map(to_float)
        download_kib = df["online_download_size"].map(to_float)
        df[total_comm_column(unit)] = kib_to_unit(upload_kib + download_kib, unit)
    return df


def resolve_folder(arg):
    """Accepts either a direct/absolute path, or a bare subfolder name
    that lives under the sibling 'results/' folder next to this script."""
    if os.path.isdir(arg):
        return arg

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, "results", arg)
    if os.path.isdir(candidate):
        return candidate

    raise SystemExit(
        f"Could not find '{arg}' as a direct path, nor as results/{arg}.\n"
        f"Looked under: {candidate}"
    )


def load_raw(folder):
    """Load every JSON file in folder into a DataFrame, field-for-field,
    exactly as stored -- no parsing, no unit conversion, no derived cols."""
    paths = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not paths:
        raise SystemExit(f"No .json files found in {folder}")

    records = []
    for path in paths:
        with open(path) as f:
            raw = json.load(f)
        raw = dict(raw)
        raw["_file"] = os.path.basename(path)
        records.append(raw)

    return pd.DataFrame(records)


def column_number_formats(unit):
    """Excel number format per column. Size columns are keyed by their
    renamed (unit-suffixed) header, see prepare_xlsx_values()."""
    formats = {
        "LAMBDA": "0.00",
        total_comm_column(unit): "0.00",
        "offline_client_comp": "0.0E+00",
        "online_client_comp": "0.0E+00",
        "online_server_comp": "0.0E+00",
        "q_CIPHERTEXT_MODULUS": "0.0E+00",
        "std_ranking": "0.0E+00",
    }
    for field in SIZE_FIELDS:
        formats[f"{field}_{unit}"] = "0.00"
    return formats


def prepare_xlsx_values(df, unit=DEFAULT_UNIT):
    """Same table, except the formatted columns become real numbers (not
    text) so Excel/Sheets/Numbers can apply true cell number formats to
    them. Size fields are converted to the given unit and renamed to
    <field>_<unit>."""
    df = df.copy()
    for field in SIZE_FIELDS:
        if field in df.columns:
            df[field] = df[field].map(lambda v: kib_to_unit(to_float(v), unit))
    df = df.rename(columns={field: f"{field}_{unit}" for field in SIZE_FIELDS})
    for col in column_number_formats(unit):
        if col in df.columns:
            df[col] = df[col].map(to_float)
    return df


def write_xlsx(df, path, unit=DEFAULT_UNIT):
    numeric_df = prepare_xlsx_values(df, unit)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        numeric_df.to_excel(writer, index=False, sheet_name="params")
        ws = writer.sheets["params"]
        header = list(numeric_df.columns)
        for col_name, fmt in column_number_formats(unit).items():
            if col_name not in header:
                continue
            col_idx = header.index(col_name) + 1  # 1-indexed, row 1 is the header
            for row in range(2, ws.max_row + 1):
                ws.cell(row=row, column=col_idx).number_format = fmt
    print(f"Wrote {path}")


def is_pareto_efficient(costs):
    """costs: (n,2) array, lower is better on both axes. Returns bool mask."""
    is_efficient = [True] * len(costs)
    for i, c in enumerate(costs):
        for j, other in enumerate(costs):
            if i == j:
                continue
            if other[0] <= c[0] and other[1] <= c[1] and (other[0] < c[0] or other[1] < c[1]):
                is_efficient[i] = False
                break
    return is_efficient


def make_tradeoff_plot(df, out_png, unit=DEFAULT_UNIT):
    total_col = total_comm_column(unit)
    needed = {total_col, "online_server_comp"}
    if not needed.issubset(df.columns):
        print(f"Skipping trade-off plot: missing {total_col} or online_server_comp.")
        return

    total_comm = df[total_col]
    server_comp = df["online_server_comp"].map(to_float)

    valid = total_comm.notna() & server_comp.notna()
    if valid.sum() == 0:
        print("Skipping trade-off plot: no rows with parseable comm/comp values.")
        return

    plot_df = df.loc[valid].copy()
    plot_df["_comm"] = total_comm[valid]
    plot_df["_comp"] = server_comp[valid]

    costs = plot_df[["_comm", "_comp"]].to_numpy()
    plot_df["_pareto"] = is_pareto_efficient(costs)

    fig, ax = plt.subplots(figsize=(8, 6))

    dominated = plot_df[~plot_df["_pareto"]]
    efficient = plot_df[plot_df["_pareto"]].sort_values("_comm")

    ax.scatter(
        dominated["_comm"], dominated["_comp"],
        color="lightgray", label="dominated", zorder=2,
    )
    if "n_LATTICE_DIMENSION" in efficient:
        sc = ax.scatter(
            efficient["_comm"], efficient["_comp"],
            c=efficient["n_LATTICE_DIMENSION"], cmap="viridis",
            edgecolor="black", label="Pareto-optimal", zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("n (lattice dimension)")
    else:
        ax.scatter(
            efficient["_comm"], efficient["_comp"],
            color="C0", edgecolor="black", label="Pareto-optimal", zorder=3,
        )
    ax.plot(efficient["_comm"], efficient["_comp"],
            color="black", linewidth=0.8, linestyle="--", zorder=1)

    ax.set_yscale("log")
    ax.set_xlabel(f"Online communication, upload + download ({unit})")
    ax.set_ylabel("Online server computation (ops, log scale)")
    ax.set_title("Communication vs. computation trade-off across runs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder",
        help="Subfolder name under results/ (e.g. 'l=192_rho=4_c=1280'), or a direct path",
    )
    ap.add_argument(
        "--out", default=None,
        help="Output file prefix (defaults to the subfolder name)",
    )
    ap.add_argument(
        "--unit", choices=OUTPUT_UNITS, default=DEFAULT_UNIT,
        help=f"Unit for communication sizes in the table and plot (default {DEFAULT_UNIT})",
    )
    args = ap.parse_args()

    folder = resolve_folder(args.folder)
    out_prefix = args.out or os.path.basename(os.path.normpath(folder))

    df = load_raw(folder)
    df = add_derived_columns(df, args.unit)

    # Sort by parsed values internally (for readability), but this never
    # changes the raw values written to the table.
    if "online_server_comp" in df.columns:
        sort_key = df["online_server_comp"].map(to_float)
        if "LAMBDA_min" in df.columns:
            df = df.assign(_sort_key=sort_key).sort_values(["LAMBDA_min", "_sort_key"]).drop(columns="_sort_key")
        else:
            df = df.assign(_sort_key=sort_key).sort_values("_sort_key").drop(columns="_sort_key")

    write_xlsx(df, os.path.join(folder, f"{out_prefix}.xlsx"), args.unit)

    make_tradeoff_plot(df, os.path.join(folder, f"{out_prefix}_tradeoff.png"), args.unit)


if __name__ == "__main__":
    main()
