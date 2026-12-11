from math import ceil

# Tiptoe Parameters:
d = 192
N_num_docs = 3_214_080  # C4: 364_868_892 # MS MARCO: 3_214_080

enc_lambda = 128
num_limbs = 8  # The number of the more significant digits of H's base-16 decomposition that are considered for calculating the product s*H
bits_per_limb = 4
seal_seed_size = 128

# Inner LWE scheme
n_inner = 2048
q_bits_inner = 64
p_bits_inner = 17

# Outer RLWE scheme
n_outer = 2048
q_bits_outer = 38
p_outer = 2 ** 16 + 1  # = 65537
p_bits_outer = 17

# ciphertext sizes
seeded_RLWE_size = seal_seed_size + n_outer * q_bits_outer
RLWE_size = 2 * n_outer * q_bits_outer

# find optimal number of clusters
clustering_costs = dict()
for clusters in range(10, 10_000, 1):
    cluster_size = ceil(N_num_docs / clusters)

    # One-time cost
    seed_A = enc_lambda

    # Offline per-query
    encrypted_s_inner = n_inner * seeded_RLWE_size  # sent from client to server
    encrypted_token_outer = num_limbs * RLWE_size * ceil(cluster_size / n_outer)  # sent from server to client

    # Online per-query
    encrypted_q_inner = d * clusters * q_bits_inner  # sent from client to server
    encrypted_qD_inner = cluster_size * q_bits_inner  # sent from server to client

    # Summed costs
    offline_up = encrypted_s_inner
    offline_down = encrypted_token_outer
    offline_total = offline_up + offline_down

    online_up = encrypted_q_inner
    online_down = encrypted_qD_inner
    online_total = online_up + online_down

    per_query_up = offline_up + online_up
    per_query_down = offline_down + online_down
    per_query_total = offline_total + online_total

    clustering_costs[clusters] = {
        "num_clusters": clusters,
        "offline_up": offline_up,
        "offline_down": offline_down,
        "online_up": online_up,
        "online_down": online_down,
        "per_query_total": per_query_total
    }
    #print(f"{clusters:4d} : {per_query_total:10d}")

best_clusters = min(clustering_costs, key=lambda c: clustering_costs[c]["per_query_total"])
best_cost = clustering_costs[best_clusters]["per_query_total"]
print(f"\nMinimum per_query_total is {best_cost}, achieved at num_clusters = {best_clusters}")
C = best_clusters
cluster_size = ceil(N_num_docs / C)


# One-time cost
seed_A = enc_lambda

# Offline per-query
encrypted_s_inner = n_inner * seeded_RLWE_size  # sent from client to server
encrypted_token_outer = num_limbs * RLWE_size * ceil(cluster_size / n_outer)  # sent from server to client

# Online per-query
encrypted_q_inner = d * C * q_bits_inner  # sent from client to server
encrypted_qD_inner = cluster_size * q_bits_inner  # sent from server to client


# Summed costs
offline_up    = encrypted_s_inner
offline_down  = encrypted_token_outer
offline_total = offline_up + offline_down

online_up = encrypted_q_inner
online_down = encrypted_qD_inner
online_total = online_up + online_down

per_query_up = offline_up + online_up
per_query_down = offline_down + online_down
per_query_total = offline_total + online_total


print("Tiptoe's communication cost (My Szenario 2)")
# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def fmt_bits(bits):
    """Human-readable byte count."""
    byts = bits / 8
    for unit, size in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if byts >= size:
            return f"{byts / size:,.2f} {unit}"
    return f"{byts:,.0f} B"


def _hline(widths, left, mid, right, fill="─"):
    return left + mid.join(fill * (w + 2) for w in widths) + right


def _row(cells, widths, aligns):
    body = "│".join(f" {c:{a}{w}} " for c, w, a in zip(cells, widths, aligns))
    return "│" + body + "│"


def table(title, headers, rows, widths, aligns):
    """rows: list of cell-tuples; use None for a horizontal separator."""
    print(f"\n{title}")
    print(_hline(widths, "┌", "┬", "┐"))
    print(_row(headers, widths, ["<"] * len(widths)))
    print(_hline(widths, "├", "┼", "┤"))
    for r in rows:
        print(_hline(widths, "├", "┼", "┤") if r is None else _row(r, widths, aligns))
    print(_hline(widths, "└", "┴", "┘"))


def section(title):
    print(f"\n{'═' * 78}\n  {title}\n{'═' * 78}")


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

section("Tiptoe communication cost — Scenario 2")

table(
    "Parameters",
    ["Scheme", "Parameter", "Value"],
    [
        ("Application", "embedding dimension  d", f"{d}"),
        ("Application", "clusters  C", f"{C}"),
        ("Application", "documents  N", f"{N_num_docs}"),
        ("Application", "cluster size  = rows of D, H", f"{cluster_size}"),
        None,
        ("Inner (LWE)", "secret dimension  n", f"{n_inner}"),
        ("Inner (LWE)", "ciphertext modulus  q", f"2^{q_bits_inner}"),
        ("Inner (LWE)", "plaintext modulus  p", f"2^{p_bits_inner}"),
        None,
        ("Outer (RLWE)", "ring degree  N'", f"{n_outer}"),
        ("Outer (RLWE)", "ciphertext modulus  q'", f"2^{q_bits_outer}"),
        ("Outer (RLWE)", "plaintext modulus  p'", f"{p_outer}"),
        None,
        ("Hint limbs", "bits per limb", f"{bits_per_limb}"),
        ("Hint limbs", "limbs kept / total", f"{num_limbs} / {q_bits_inner/bits_per_limb}"),
    ],
    [14, 30, 14],
    ["<", "<", ">"],
)

table(
    "Derived quantities",
    ["Quantity", "Value"],
    [
        None,
        ("Squished ciphertext", fmt_bits(seeded_RLWE_size)),
        ("Evaluated ciphertext", fmt_bits(RLWE_size)),
    ],
    [46, 18],
    ["<", ">"],
)

table(
    "Communication",
    ["Phase", "Dir", "Component", "Bits", "Size"],
    [
        ("One-time", "up", "Seed for A", f"{seed_A:,}", fmt_bits(seed_A)),
        None,
        ("Offline", "up", "Enc_outer(s) — one ct per s_i",
         f"{offline_up:,}", fmt_bits(offline_up)),
        ("Offline", "down", "Token — limb cts of H·s",
         f"{offline_down:,}", fmt_bits(offline_down)),
        ("Offline", "", "subtotal", f"{offline_total:,}", fmt_bits(offline_total)),
        None,
        ("Online", "up", "SimplePIR query (len d·C)",
         f"{online_up:,}", fmt_bits(online_up)),
        ("Online", "down", "SimplePIR answer (len rows)",
         f"{online_down:,}", fmt_bits(online_down)),
        ("Online", "", "subtotal", f"{online_total:,}", fmt_bits(online_total)),
        None,
        ("Per query", "up", "", f"{per_query_up:,}", fmt_bits(per_query_up)),
        ("Per query", "down", "", f"{per_query_down:,}", fmt_bits(per_query_down)),
        ("Per query", "", "TOTAL", f"{per_query_total:,}", fmt_bits(per_query_total)),
    ],
    [10, 5, 30, 14, 12],
    ["<", "<", "<", ">", ">"],
)

print(f"\n  Offline share of per-query traffic : "
      f"{100 * offline_total / per_query_total:.1f} %")
print(f"  Upload share of per-query traffic  : "
      f"{100 * per_query_up / per_query_total:.1f} %")

