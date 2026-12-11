from math import ceil, log, log2

d = 768
N_num_docs = 3_213_835 #364_868_892 # 3_202_481
C = 131
cluster_size = ceil(N_num_docs / C)
r = 2

# RLWE and LWE scheme
enc_lambda = 128
n = 2048
q = 5764353168150529
q_bits = 53 #ceil(log(q, 2))
LWE_keyswitching_base = 3
LWE_keyswitching_base_expansion = ceil(log(q, LWE_keyswitching_base))
RGSW_base = 28
RGSW_base_expansion = ceil(log(q, RGSW_base))

s = ceil(cluster_size / n)

# ciphertext sizes
seed = enc_lambda
single_download_size = s * 2 * n * q_bits

def pad_to_byte(bits):
    return 8 * ceil(bits / 8)

# Evaluation Keys
automorphism_keys = LWE_keyswitching_base_expansion * (q_bits * n) * log(n, 2)
RGSW_keys = RGSW_base_expansion * (q_bits * n)  # *2 if RGSW unpacking trick with sk^2 is not used
keys = pad_to_byte(seed + automorphism_keys + RGSW_keys)

# Upload
upload_cost = r * seed + pad_to_byte(r* d * q_bits) + pad_to_byte(C * RGSW_base_expansion * q_bits)

# Download
download_cost = r * pad_to_byte(single_download_size)

# Total
per_query_total = upload_cost + download_cost


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────


def _hline(widths, left, mid, right, fill="─"):
    return left + mid.join(fill * (w + 2) for w in widths) + right


def _row(cells, widths, aligns):
    body = "│".join(f" {c:{a}{w}} " for c, w, a in zip(cells, widths, aligns))
    return "│" + body + "│"


def table(title, headers, rows, widths, aligns):
    print(f"\n{title}")
    print(_hline(widths, "┌", "┬", "┐"))
    print(_row(headers, widths, ["<"] * len(widths)))
    print(_hline(widths, "├", "┼", "┤"))
    for rw in rows:
        print(_hline(widths, "├", "┼", "┤") if rw is None else _row(rw, widths, aligns))
    print(_hline(widths, "└", "┴", "┘"))


def section(title):
    print(f"\n{'═' * 78}\n  {title}\n{'═' * 78}")


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def fmt_bits(bits):
    byts = bits / 8
    for unit, size in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if byts >= size:
            return f"{byts / size:,.2f} {unit}"
    return f"{byts:,.0f} B"

def fmt_mib(bits, decimals=4):
    """Bits -> MiB, always MiB so the column is directly comparable."""
    return f"{bits / 8 / 2 ** 20:,.{decimals}f}"


table(
    "Parameters",
    ["Scheme", "Parameter", "Value"],
    [
        ("Application", "embedding dimension  d", f"{d}"),
        ("Application", "clusters  C", f"{C:,}"),
        ("Application", "documents  N", f"{N_num_docs:,}"),
        ("Application", "cluster size", f"{cluster_size:,}"),
        ("Application", "repetitions  r", f"{r}"),
        None,
        ("RLWE", "ring degree  n", f"{n:,}"),
        ("RLWE", "ciphertext modulus  q", f"2^{q_bits}"),
        None,
        ("Gadget", "LWE ks base / length",
         f"{LWE_keyswitching_base} / {LWE_keyswitching_base_expansion}"),
        ("Gadget", "RGSW base / length",
         f"{RGSW_base} / {RGSW_base_expansion}"),
    ],
    [14, 30, 16],
    ["<", "<", ">"],
)

table(
    "Communication",
    ["Phase", "Dir", "Component", "Bits", "Size (MiB)"],    [
        ("One-time", "up", "Automorphism keys",
         f"{automorphism_keys:,}", fmt_mib(automorphism_keys)),
        ("One-time", "up", "RGSW keys", f"{RGSW_keys:,}", fmt_mib(RGSW_keys)),
        ("One-time", "up", "PRG seed", f"{seed:,}", fmt_mib(seed)),
        ("One-time", "", "subtotal", f"{keys:,}", fmt_mib(keys)),
        None,
        #("Query", "up", "Query seeds (r)", f"{up_seeds:,}", fmt_bits(up_seeds)),
        #("Query", "up", "LWE query (r·d)", f"{up_lwe:,}", fmt_bits(up_lwe)),
        #("Query", "up", "RGSW selection (C)", f"{up_rgsw:,}", fmt_bits(up_rgsw)),
        ("Query", "", "subtotal up", f"{upload_cost:,}", fmt_mib(upload_cost)),
        None,
        ("Query", "down", f"Response (r·s = {r * s} cts)",
         f"{download_cost:,}", fmt_mib(download_cost)),
        None,
        ("Per query", "", "TOTAL", f"{per_query_total:,}", fmt_mib(per_query_total)),
    ],
    [10, 5, 30, 16, 12],
    ["<", "<", "<", ">", ">"],
)
