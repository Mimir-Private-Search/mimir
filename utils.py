import csv
from math import cbrt, ceil, erfc, isqrt, sqrt
from sympy import isprime
    
def bits_to_readable(bits: int) -> str:
    """Convert a number of bits to a human‑readable size (B, KiB, MiB, or GiB).
    Binary prefixes: every step is a factor of 1024, not 1000."""
    if bits < 0:
        raise ValueError("bits must be non-negative")
    bytes_ = bits / 8
    if bytes_ < 1:
        return f"{bytes_:.2f} B"
    if bytes_ < 1024:
        return f"{bytes_:.0f} B" if bytes_.is_integer() else f"{bytes_:.2f} B"
    kib = bytes_ / 1024
    if kib < 1024:
        return f"{kib:.2f} KiB"
    mib = kib / 1024
    if mib < 1024:
        return f"{mib:.2f} MiB"
    gib = mib / 1024
    return f"{gib:.2f} GiB"

BINARY_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}

def bits_to_unit(bits: int, unit: str) -> float:
    """Convert a number of bits to a size in one fixed binary unit
    (B, KiB, MiB or GiB) -- unlike bits_to_readable, which picks the unit
    by magnitude and returns a string."""
    return bits / 8 / BINARY_UNITS[unit]

def crt_decomposition(q: int, length: int) -> list[int]:
    assert(q > 1)
    assert(length > 0)
    
    if length <=3:
        return trivial_crt_decomposition(q, length)
    
    candidate, primes, product = 2, [], 1
    while len(primes) < length:
        if isprime(candidate):
            product *= candidate
            primes.append(candidate)
        candidate += 1
    
    index_smallest_prime = 0
    if product < q:
        while product < q:
            if isprime(candidate):
                product *= candidate
                primes.append(candidate)
                product //= primes[index_smallest_prime]
                index_smallest_prime += 1
            candidate += 1
            
    return primes[index_smallest_prime:]

def get_decomp_vector_length(q: int, B: int) -> int:
    d = 0
    val = B
    while val <= q:
        val *= B
        d += 1
    
    return d + 1

def get_dfr(p, q, std, num_coeffs):
    """Probability that ANY of `num_coeffs` decrypted coefficients is wrong.
    Union bound over the coefficients -- valid without assuming the failure
    events are independent, which they are not (all response ciphertexts
    derive from the same query ciphertexts)."""
    # round(q / p) in exact integer arithmetic (round half up). q / p as a
    # float silently loses precision once q exceeds 2**53, which it does for
    # every q at or above 54 bits.
    delta = (2 * q + p) // (2 * p)
    per_coeff = erfc(delta / (2 * sqrt(2) * std))
    return min(1.0, num_coeffs * per_coeff)

def num_decrypted_coeffs(n, r, C, N_docs):
    """n coefficients per response ciphertext, times the
    r * ceil(N_docs / (n*C)) response ciphertexts the client decrypts.
    The ceiling is done in integer arithmetic: N_docs / (n*C) as a float
    would round near the exact-integer boundaries at large N_docs."""
    return n * r * -(-N_docs // (n * C))

def get_p(l: int, emb_prec: int) -> int:
    return 2 * l * ((2 ** (emb_prec - 1)) ** 2) + 1

def load_data_from_csv(filename):
    """Read one sentence per line from a CSV file."""
    sentences = []
    with open(filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) > 0:
                sentences.append(row[0])
    return sentences

def log2_exact(n: int) -> int:
    """Exact log2 for a power of two n. Avoids floating-point log2 rounding risk."""
    assert n & (n - 1) == 0, "n must be a power of two"
    return n.bit_length() - 1

def prime_decomposition(q: int) -> list[int]:
    if q < 2:
        raise ValueError("q must be greater than 1")
    
    i, primes, product = 2, [], 1
    while product < q:
        if isprime(i):
            product *= i
            primes.append(i)
        i+=1
        
    return primes

def q_in_bits(q: int) -> int:
    """Exact ceil(log2(q)) for integer q >= 1. Avoids float log2 rounding risk near
    powers of two, which can silently overcount by one bit under ceil(log2(q))."""
    return (q - 1).bit_length()

def integer_cbrt(q: int) -> int:
    """Exact floor(q ** (1/3)) for q >= 0. math.cbrt is a float, so it can
    land on the wrong side of an integer boundary for large q; this corrects
    its result instead of trusting it."""
    root = int(cbrt(q))
    while root > 0 and root ** 3 > q:
        root -= 1
    while (root + 1) ** 3 <= q:
        root += 1
    return root

def trivial_crt_decomposition(q: int, length: int):
    # isqrt/integer_cbrt rather than int(sqrt(q))/int(cbrt(q)): a float root
    # that rounds the wrong way yields moduli whose product no longer covers
    # q, which is the one property this decomposition has to guarantee.
    if length == 1:
        return [q]
    elif length == 2:
        root = isqrt(q)
        return [root + 1, root + 2]
    elif length == 3:
        root = integer_cbrt(q)
        if root % 2 == 0:
            root +=1
        return [root, root + 1, root + 2]
    raise ValueError(f"trivial_crt_decomposition handles length 1 to 3, got {length}")