from math import sqrt
from utils import get_decomp_vector_length

def decomp_var(n: int, q: int, var: float, B: int) -> float:
    return n * var * get_decomp_vector_length(q, B) * ((B // 2) ** 2)

def lwe_to_rlwe_var(n: int, q: int, var_init: float, B: int) -> float:
    return var_init + (1/3) * (n ** 2 - 1) * decomp_var(n, q, var_init, B)

def ptxt_mul_var(n: int, emb_prec: int, var_rlwe: float) -> float:
    return n * (4 ** (emb_prec - 1)) * var_rlwe

def ranking_computation_std(n: int, q: int,l: int, C: int, sigma: float, emb_prec: int, B_ks: int, B_prime: int, print_log = False) -> float:
    var_init = sigma ** 2
    var_switch = lwe_to_rlwe_var(n, q, var_init, B_ks)
    var_absorption = ptxt_mul_var(n, emb_prec, var_switch)
    var_scores = var_absorption * l
    var_rgsw_skm = rgsw_skm_var(n, q, var_init, B_ks, B_prime)
    var_rgsw_rlwe_0 = rgsw_rlwe_mult_var(n, q, B_prime, var_rgsw_skm, var_switch, var_scores, 0)
    var_rgsw_rlwe_1 = rgsw_rlwe_mult_var(n, q, B_prime, var_rgsw_skm, var_switch, var_scores, 1)
    var_total = (C - 1) * var_rgsw_rlwe_0 + var_rgsw_rlwe_1
    std_total = sqrt(var_total)
    
    if print_log:
        ranking_noise_breakdown(n, q, l, C, sigma, emb_prec, B_ks, B_prime, var_scores, var_switch, var_absorption, var_rgsw_rlwe_0, var_rgsw_rlwe_1, var_total, std_total)
        
    return std_total

def rgsw_rlwe_mult_var(n: int, q: int, B_prime: int, var_rgsw_skm: float, var_rgsw_m: float, var_rlwe: float, message_rgsw: int) -> float:
    return decomp_var(n, q, var_rgsw_skm + var_rgsw_m, B_prime) + (message_rgsw ** 2) * var_rlwe

def rgsw_skm_var(n: int, q: int, var_init: float, B_ks: int, B_prime: int) -> float:    
    return decomp_var(n, q, var_init, B_prime) + n * lwe_to_rlwe_var(n, q, var_init, B_ks)

def std_bound(n: int, q: int,l: int, C: int, sigma: float, emb_prec: int, B_ks: int, B_prime: int):
    d_ks = get_decomp_vector_length(q, B_ks)
    d_prime = get_decomp_vector_length(q, B_prime)
    
    return sqrt(
        (n ** 2) * C * (
            (d_prime ** 2) * (B_prime ** 4) + (n ** 3) * d_ks * d_prime * (B_prime ** 2) * (B_ks ** 2) + (4 ** emb_prec) * (n ** 2) * l * d_ks * (B_ks ** 2)
            ) * (sigma ** 2)
        )
    
def ranking_noise_breakdown(n: int, q: int,l: int, C: int, sigma: float, emb_prec: int, B_ks: int, B_prime: int, var_scores: float, var_switch: float, var_absorption: float, var_rgsw_rlwe_0: float, var_rgsw_rlwe_1: float, var_total: float, std_total: float):
    print("----- Ranking Computation Noise Variance Breakdown -----")
    print("\nInputs:")
    print("n, security parameter:", n)
    print("q, ciphertext modulus:", q)
    print("l, embedding vector length:", l)
    print("C, number of clusters:", C)
    print("sigma, standard deviation of the Gaussian noise:", sigma)
    print("emb_prec, embedding precision in bits:", emb_prec)
    print("\nStep-by-step Variances:")
    print(f"var_lwe_rlwe_switch: ", "{:.2e}".format(var_switch))
    print(f"var_absorption: ", "{:.2e}".format(var_absorption))
    print(f"var_scores: ", "{:.2e}".format(var_scores))
    print(f"var_rgsw_rlwe_0: ", "{:.2e}".format(var_rgsw_rlwe_0))
    print(f"var_rgsw_rlwe_1: ", "{:.2e}".format(var_rgsw_rlwe_1))
    print(f"var_total: ", "{:.2e}".format(var_total))
    print(f"std_total: ", "{:.2e}".format(std_total))
    
    std_bound_value = std_bound(n, q, l, C, sigma, emb_prec, B_ks, B_prime)
    print(f"std_bound: ", "{:.2e}".format(std_bound_value))