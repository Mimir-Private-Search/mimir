from math import ceil
from utils import log2_exact, q_in_bits


def decrypt_cost(n: int, N: int, C: int, r: int) -> int:
    return r * per_cluster_poly_count(n, N, C) * n


def encrypted_sk_cost(n: int, delta: int) -> int:
    return delta * (ntt_cost(n) + 2 * n) + n


def encrypted_sk_size(n: int, q: int, delta: int) -> int:
    return delta * rlwe_poly_size(n, q)


def ks_keys_gen_cost(n: int, d: int) -> int:
    return d * (ntt_cost(n) + 2 * n)


def ks_keys_size(n: int, q: int, d: int) -> int:
    return d * log2_exact(n) * rlwe_poly_size(n, q)


def lwe_to_rlwe_cost(n: int, d: int) -> int:
    # n * log2(n) * (((d + 1) / 2) * log2(n) + 2 * d), rearranged to avoid float
    # division: n is always even (a power of two), so the numerator below is
    # always even and the final division by 2 is always exact.
    numerator = n * log2_exact(n) * ((d + 1) * log2_exact(n) + 4 * d)
    assert numerator % 2 == 0, "unexpected odd numerator in lwe_to_rlwe_cost"
    return numerator // 2


def lwe_prime_to_rgsw_cost(n: int, d: int, delta: int) -> int:
    # Same rearrangement as lwe_to_rlwe_cost for the second term.
    second_term_numerator = delta * n * ((delta + 1) * log2_exact(n) + 4 * delta)
    assert second_term_numerator % 2 == 0, "unexpected odd numerator in lwe_prime_to_rgsw_cost"
    return delta * lwe_to_rlwe_cost(n, d) + second_term_numerator // 2


def ntt_cost(n: int) -> int:
    return (n // 2) * log2_exact(n)


def offline_client_cost(n: int, d: int, delta: int) -> int:
    return (
        sk_ntt_cost(n) +
        ks_keys_gen_cost(n, d) +
        encrypted_sk_cost(n, delta)
    )


def offline_server_cost(n: int, N: int, C: int, r: int, l: int) -> int:
    return C * r * l * per_cluster_poly_count(n, N, C) * ntt_cost(n)


def offline_upload_size(n: int, q: int, d: int, delta: int, security_level: float) -> int:
    return (
        seed_size(security_level) +
        ks_keys_size(n, q, d) +
        encrypted_sk_size(n, q, delta)
    )


def online_client_cost(n: int, N: int, C: int, l: int, delta: int, r: int) -> int:
    return (
        quemb_enc_cost(n, l, r) +
        unitvec_enc_cost(n, C, delta) +
        decrypt_cost(n, N, C, r) +
        r * per_cluster_poly_count(n, N, C) * ntt_cost(n)
    )


def online_download_size(n: int, q: int, N: int, C: int, r: int) -> int:
    return 2 * r * per_cluster_poly_count(n, N, C) * rlwe_poly_size(n, q)


def online_server_cost(n: int, N: int, C: int, l: int, d: int, delta: int, r: int) -> int:
    return (
        r * l * lwe_to_rlwe_cost(n, d) +
        C * lwe_prime_to_rgsw_cost(n, d, delta) +
        ptxt_mul_cost(n, N, C, l, r) +
        r * C * per_cluster_poly_count(n, N, C) * rlwe_rgsw_mult_cost(n, delta)
    )


def online_upload_size(q: int, security_level: float, C: int, l: int, delta: int, r: int) -> int:
    return (
        seed_size(security_level) +
        quemb_enc_size(q, l, r) +
        unitvec_enc_size(q, C, delta)
    )


def per_cluster_poly_count(n: int, N: int, C: int) -> int:
    # Integer ceiling: N / (n * C) as a float would round near the
    # exact-integer boundaries at large N.
    return -(-N // (n * C))


def ptxt_mul_cost(n: int, N: int, C: int, l: int, r: int) -> int:
    return 2 * n * r * C * l * per_cluster_poly_count(n, N, C)


def quemb_enc_cost(n: int, l: int, r: int) -> int:
    return n * l * r


def quemb_enc_size(q: int, l: int, r: int) -> int:
    return l * r * q_in_bits(q)


def rlwe_poly_size(n: int, q: int) -> int:
    return n * q_in_bits(q)


def rlwe_rgsw_mult_cost(n: int, delta: int) -> int:
    return n * ((delta + 1) * log2_exact(n) + 4 * delta)


def seed_size(security_level: float) -> int:
    return ceil(security_level)


def sk_ntt_cost(n: int) -> int:
    return ntt_cost(n)


def unitvec_enc_cost(n: int, C: int, delta: int) -> int:
    return n * C * delta


def unitvec_enc_size(q: int, C: int, delta: int) -> int:
    return C * delta * q_in_bits(q)