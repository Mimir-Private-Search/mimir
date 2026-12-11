import os
from math import log, gcd

from sage.all import *

import numpy as np

from toy_workflow.parameters import n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS, PLAINTEXT_MODULUS, LAMBDA, \
    l_EMBEDDING_DIM, SECRET_DISTRIBUTION, sigma_STANDARD_DEV, Delta_ENCODING_FACTOR, LAMBDA_BYTES, \
    KS_DECOMP_LENGTH, KS_DECOMP_BASE, RGSW_DECOMP_BASE, RGSW_DECOMP_LENGTH, DOCS_IN_CLUSTER, DOCS_IN_CLUSTER_SPLIT

print(f'The LWE Params are: n={n_LATTICE_DIMENSION}, q={q_CIPHERTEXT_MODULUS}, p={PLAINTEXT_MODULUS}, lambda={LAMBDA}')
# Sage polynomial ring
Rx = PolynomialRing(Integers(q_CIPHERTEXT_MODULUS), 'x')
x = Rx.gen()
f = x ** n_LATTICE_DIMENSION + 1
Rq = Rx.quotient(f, 'a')
a = Rq.gen()  # For automorphisms


"""
LWE Encryption
"""
# create encryption keys
def expand_public_key_from_seed(seed: bytes):
    seed_int = int.from_bytes(seed, "little")
    rng = np.random.default_rng(seed_int)
    return rng.integers(0, q_CIPHERTEXT_MODULUS, size=(l_EMBEDDING_DIM, n_LATTICE_DIMENSION), dtype=np.int64)


def get_LWE_secret_key():
    if SECRET_DISTRIBUTION == "ternary":
        return np.random.randint(-1, 2, size=(n_LATTICE_DIMENSION), dtype=np.int64)


def get_LWE_error():
    return int(np.round(np.random.normal(0, sigma_STANDARD_DEV)))


def encode_message(message, plaintext_module=None, console_log=True):
    if plaintext_module is None:
        return np.round(Delta_ENCODING_FACTOR * message).astype(int)
    else:
        delta = q_CIPHERTEXT_MODULUS / plaintext_module
        if console_log:
            print(
                f'Encoding message {message} under plaintext_module {plaintext_module} -> {np.round(delta * message).astype(int)}')
        return np.round(delta * message).astype(int)


def LWE_encrypt(message, secret_key, seed, plaintext_module=None, rng=None, console_log=True):
    encoded_message = encode_message(message, plaintext_module=plaintext_module, console_log=console_log)
    if console_log:
        print(f'The encoded message is {encoded_message}')
    error = np.array([get_LWE_error() for _ in range(l_EMBEDDING_DIM)])
    if console_log:
        print(f'The error has length {l_EMBEDDING_DIM}, error={error}')
    if rng:
        A_public_key = rng.integers(0, q_CIPHERTEXT_MODULUS, size=(l_EMBEDDING_DIM, n_LATTICE_DIMENSION),
                                    dtype=np.int64)
    else:
        A_public_key = expand_public_key_from_seed(seed)
    if console_log:
        print(
            f'The public key has length n={len(A_public_key[0])},m={len(A_public_key)}, a_public_key=\n{A_public_key}')
    ciphertext = (seed, (-A_public_key.dot(secret_key) + error + encoded_message) % q_CIPHERTEXT_MODULUS)
    if rng:
        return ciphertext[1]
    return ciphertext


def quantize_to_plaintext_space(x, plaintext_modulus=None, console_log=True):
    # center mod q
    # x_centered = ((x + q_CIPHERTEXT_MODULUS//2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS//2
    # scale down
    if plaintext_modulus is None:
        m = np.round(x / Delta_ENCODING_FACTOR).astype(int)
        # reduce mod plaintext modulus
        return m % PLAINTEXT_MODULUS
    else:
        delta = q_CIPHERTEXT_MODULUS / plaintext_modulus
        if console_log:
            print(
                f'We are quantizing the encoded message {x} over ZZ_{plaintext_modulus} -> {(np.round(x / delta).astype(int)) % plaintext_modulus}')
        m = np.round(x / delta).astype(int)
        # reduce mod plaintext modulus
        return m % plaintext_modulus


def LWE_decrypt(ciphertext, secret_key, return_noisy_message=False, console_log=True):
    seed, b = ciphertext
    # expand public key
    A_public_key = expand_public_key_from_seed(seed)
    # apply secret key
    message_plus_error = (b + A_public_key.dot(secret_key)) % q_CIPHERTEXT_MODULUS
    if console_log:
        print(f'The erroneous message is {message_plus_error}')
    if return_noisy_message:
        return quantize_to_plaintext_space(message_plus_error), message_plus_error
    return quantize_to_plaintext_space(message_plus_error)


"""
RLWE Encryption
"""
# create second key to switch to RLWE
def get_RLWE_secret_key():
    if SECRET_DISTRIBUTION == "ternary":
        return Rq([e for e in np.random.randint(-1, 2, size=(n_LATTICE_DIMENSION), dtype=np.int64)])


def RLWE_encrypt(message, secret_key, a, console_log=True):
    encoded_message = encode_message(message)
    message_polynomial = Rq([e for e in encoded_message])
    if console_log:
        print(f'The encoded message is {message_polynomial} = {message_polynomial.list()}')
    RLWE_error = get_RLWE_error()
    if console_log:
        print(f'RLWE error is {RLWE_error}')
    RLWE_ct = (a, -a * secret_key + RLWE_error + message_polynomial)
    return RLWE_ct


def RLWE_decrypt(ciphertext, secret_key, plaintext_modulus=None, return_noisy_message=False, console_log=True):
    a, b = ciphertext
    # apply secret key
    message_plus_error = b + a * secret_key
    if console_log:
        print(f'Before Rounding the encoded message is {message_plus_error.list()}')
    if return_noisy_message:
        return [
            int(quantize_to_plaintext_space(int(coeff), plaintext_modulus=plaintext_modulus, console_log=console_log))
            for coeff in message_plus_error.list()], message_plus_error.list()
    return [int(quantize_to_plaintext_space(int(coeff), plaintext_modulus=plaintext_modulus, console_log=console_log))
            for coeff in message_plus_error.list()]


"""
Conversion of Vectors of ZZ_q^n to polynomials of R_q = ZZ[X]/(X^n +1)
"""
def vector_to_polynomial(vector, console_log=True):
    coeffs = [int(c) % q_CIPHERTEXT_MODULUS for c in vector]
    if console_log:
        print(f'The polynomial of the LWE vector {vector} is {Rq(coeffs)}')
    return Rq(coeffs)


def tao_inverse(polynomial):
    coeffs = polynomial.lift().coefficients(sparse=False)
    coeffs += [0] * (n_LATTICE_DIMENSION - len(coeffs))  # fill empty coefficients
    new_coeffs = []
    for j in range(n_LATTICE_DIMENSION):
        c = coeffs[(n_LATTICE_DIMENSION - j) % n_LATTICE_DIMENSION]
        if j >= 1:
            c = -c
        new_coeffs.append(c)
    return polynomial.parent()(new_coeffs)


"""
Gadget Decomposition. The Basis is defined by KS_DECOMP_BASE.
"""
def decompose_into_base(x):
    if KS_DECOMP_BASE == 2:
        return [(x >> i & 1) for i in
                range(0, KS_DECOMP_LENGTH)]  # reversed() would change order of binary representation
    else:
        digits = []
        while x > 0:
            digits.append(x % KS_DECOMP_BASE)
            x = int(x / KS_DECOMP_BASE)
        digits += [0] * (KS_DECOMP_LENGTH - len(digits))
        return digits


# recompose g
def recompose_with_gadget():
    g = [KS_DECOMP_BASE ** i for i in range(0, KS_DECOMP_LENGTH)]
    return g


"""
Key Switching - Key (KSK) Generation and Key Switching
"""
def expand_KS_public_key_from_seed(seed, rng=None):
    if not rng:
        seed_int = int.from_bytes(seed, "little")
        rng = np.random.default_rng(seed_int)
    return [Rq([i for i in rng.integers(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION, dtype=np.int64)]) for _ in
            range(KS_DECOMP_LENGTH)]


def get_RLWE_error():
    coeffs = [int(np.round(np.random.normal(0, sigma_STANDARD_DEV))) for _ in range(n_LATTICE_DIMENSION)]
    return Rq(coeffs)


# LWE to RLWE Switching
def decompose_polynomial_into_base(polynomial):
    coefficients = polynomial.list()
    decomposed_coefficients = []
    for coefficient in coefficients:
        decomposed_coefficients.append(decompose_into_base(int(coefficient)))
    decomposed_polynomials = []
    for i in range(KS_DECOMP_LENGTH):
        coeffs = [int(decomposed_coefficients[j][i]) for j in range(n_LATTICE_DIMENSION)]
        decomposed_polynomials.append(Rq(coeffs))
    return np.array(decomposed_polynomials)


def get_KSK(s_old, s_new, rng_from_seed=None):
    if not rng_from_seed:
        seed_KS_key = os.urandom(LAMBDA_BYTES)
        a_KS = expand_KS_public_key_from_seed(seed_KS_key)
    else:
        a_KS = expand_KS_public_key_from_seed(None, rng=rng_from_seed)
    errors_KS = [get_RLWE_error() for _ in range(0, KS_DECOMP_LENGTH)]
    b_KS = np.array(
        [-1 * s_new * a_KS[i] + s_old * recompose_with_gadget()[i] + errors_KS[i] for i in range(0, KS_DECOMP_LENGTH)])
    # print(f'The expanded KSK has length (n={len(a_KS)}, n={len(a_KS)}), a_KS_public_key=\n{a_KS}, b_KS=\n{b_KS}')
    if not rng_from_seed:
        return (seed_KS_key, b_KS)
    return (b_KS)


def KeySwitch(KSK, ct, seed=True):
    if seed:
        seed_KSK, KSK_b = KSK
        KSK_a = expand_KS_public_key_from_seed(seed_KSK)
    else:
        KSK_a, KSK_b = KSK
    ct_a, ct_b = ct
    switched_ct_a = decompose_polynomial_into_base(ct_a).dot(np.array(KSK_a))
    # print(f'The switched polynomial a is {switched_ct_a}')
    switched_ct_b = decompose_polynomial_into_base(ct_a).dot(np.array(KSK_b)) + ct_b
    # print(f'The switched polynomial b is {switched_ct_b}')
    return (switched_ct_a, switched_ct_b)


"""
Evaluation of Automorphisms
"""
def get_automorphism(degree):
    assert gcd(degree, 2 * n_LATTICE_DIMENSION) == 1
    return Rq.hom([a ** degree])


def get_automorphism_key(degree, secret_key, rng_from_seed=None):
    tau_d = get_automorphism(degree)
    auto_key = get_KSK(tau_d(secret_key), secret_key, rng_from_seed=rng_from_seed)
    return auto_key


def evaluate_automorphism(ct, degree, auto_key, seed_for_auto_keys=True):
    tau_d = get_automorphism(degree)
    ct_a, ct_b = ct
    tau_d_ct = (tau_d(ct_a), tau_d(ct_b))
    evaluated_ct = KeySwitch(auto_key, tau_d_ct, seed=seed_for_auto_keys)
    return evaluated_ct


# generate automorphism keys for field trace
def generate_automorphism_keys(secret_key, console_log=True, rng_from_seed=None):
    auto_keys = []
    for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
        d = pow(2, log(n_LATTICE_DIMENSION, 2) - (k + 1) + 1) + 1
        assert (gcd(d, 2 * n_LATTICE_DIMENSION) == 1)
        if console_log:
            print(f'Generating automorphism key for tau_{d}...')
        auto_keys.append(get_automorphism_key(d, secret_key, rng_from_seed=rng_from_seed))
    return auto_keys


# expands all automorphism keys from one single seed
def expand_automorphism_keys(auto_keys, seed):
    seed_int = int.from_bytes(seed, "little")
    rng_from_seed = np.random.default_rng(seed_int)
    expanded_auto_keys = []
    for key in auto_keys:
        expanded_a = expand_KS_public_key_from_seed(None, rng=rng_from_seed)
        expanded_auto_keys.append((expanded_a, key))
    return expanded_auto_keys


# eval trace
def evaluate_trace(ct, auto_keys, seed_for_auto_keys=True, normalize=True, secret_key=None, console_log=True):
    assert (int(log(n_LATTICE_DIMENSION, 2)) == log(n_LATTICE_DIMENSION, 2))  # n must be power of 2
    if normalize:
        # scale with inverse of trace scaling factor (does not make a difference if before or after ( (delta*inverse)*2**log(n) == (delta*2**log(n)) * inverse
        trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
        # trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, PLAINTEXT_MODULUS)
        if console_log:
            print(
                f'The inverse ({n_LATTICE_DIMENSION} in ZZ_{q_CIPHERTEXT_MODULUS}) of the scaling factor during trace evaluation is {trace_scaling_factor_inverse}')
        ct = (ct[0] * trace_scaling_factor_inverse, ct[1] * trace_scaling_factor_inverse)

    sum_ct = [ct[0], ct[1]]
    for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
        d = pow(2, log(n_LATTICE_DIMENSION, 2) - (k + 1) + 1) + 1
        assert (gcd(d, 2 * n_LATTICE_DIMENSION) == 1)
        if console_log:
            print(f'Evaluating tau_{d}...')
        auto_key = auto_keys[k]
        evaluated_ct = evaluate_automorphism(sum_ct, d, auto_key, seed_for_auto_keys=seed_for_auto_keys)
        if console_log and secret_key is not None:
            print(f'tao_{d}(message) = {RLWE_decrypt(evaluated_ct, secret_key)}')
        sum_ct[0] = sum_ct[0] + evaluated_ct[0]
        sum_ct[1] = sum_ct[1] + evaluated_ct[1]
        if console_log:
            print(f'The sum_ct is {sum_ct}')
        if console_log and secret_key is not None:
            decrypted_message = RLWE_decrypt(sum_ct, secret_key)
            print(f'The decrypted message is {decrypted_message}')
    return sum_ct


"""
RLWE-RGSW-Multiplication
"""
# expand RLWE polynomial a from random seed
def expand_RLWE_randomness_from_seed(seed, rng=None):
    if not rng:
        seed_int = int.from_bytes(seed, "little")
        rng = np.random.default_rng(seed_int)
    return Rq([i for i in rng.integers(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION, dtype=np.int64)])


# create RLWE_prime cts as part of RGSW ct
def RLWE_prime_encrypt(secret_key, message_Rq_polynomial, rng_from_seed=None, console_log=True):
    gadget_vector = RGSW_recompose_with_gadget()

    ct = []
    for k in range(RGSW_DECOMP_LENGTH):
        # encoded_message = encode_message(RGSW_message)
        gadget_message_polynomial = gadget_vector[k] * message_Rq_polynomial
        if console_log:
            print(
                f'The message to encrypt is ({gadget_vector[k]})*({message_Rq_polynomial})={gadget_message_polynomial}')
        if rng_from_seed:
            RLWE_a_k = expand_RLWE_randomness_from_seed(rng_from_seed, rng=rng_from_seed)
        else:
            RLWE_a_k = Rq.random_element()
        if console_log:
            print(f'RLWE public a_{k} is {RLWE_a_k}')
        RLWE_error = get_RLWE_error()
        if console_log:
            print(f'RLWE error is {RLWE_error}')
        RLWE_ct = (RLWE_a_k, -RLWE_a_k * secret_key + RLWE_error + gadget_message_polynomial)

        if console_log:
            print(f'RLWE_prime_{k} ct is {RLWE_ct}')
        if rng_from_seed:
            ct.append(RLWE_ct[1])
        else:
            ct.append(RLWE_ct)
    return ct


# decompose RLWE ct into small polynomials
def RGSW_decompose_into_base(x):
    if RGSW_DECOMP_BASE == 2:
        return [(x >> i & 1) for i in
                range(0, RGSW_DECOMP_LENGTH)]  # reversed() would change order of binary representation
    else:
        digits = []
        while x > 0:
            digits.append(x % RGSW_DECOMP_BASE)
            x = int(x / RGSW_DECOMP_BASE)
        digits += [0] * (RGSW_DECOMP_LENGTH - len(digits))
        return digits


# recompose g
def RGSW_recompose_with_gadget():
    g = [RGSW_DECOMP_BASE ** i for i in range(0, RGSW_DECOMP_LENGTH)]
    return g


# Gadget Decomposition of the RLWE ct
def RGSW_decompose_polynomial_into_base(polynomial):
    coefficients = polynomial.list()
    decomposed_coefficients = []
    for coefficient in coefficients:
        decomposed_coefficients.append(RGSW_decompose_into_base(int(coefficient)))
    decomposed_polynomials = []
    for i in range(RGSW_DECOMP_LENGTH):
        coeffs = [int(decomposed_coefficients[j][i]) for j in range(n_LATTICE_DIMENSION)]
        decomposed_polynomials.append(Rq(coeffs))
    return np.array(decomposed_polynomials)


# multiplication of RLWE with RGSW
def multiply_RLWE_RGSW(RLWE_ct, RGSW_ct):
    decomposed_RLWE_ct = RGSW_decompose_polynomial_into_base(RLWE_ct[0]), RGSW_decompose_polynomial_into_base(
        RLWE_ct[1])

    sum_ct_0 = []
    sum_ct_1 = []
    for k in range(RGSW_DECOMP_LENGTH):
        # a * RGSW[0]
        sum_ct_0.append(decomposed_RLWE_ct[0][k] * RGSW_ct[0][k][0])
        sum_ct_1.append(decomposed_RLWE_ct[0][k] * RGSW_ct[0][k][1])
        # b * RGSW[1]
        sum_ct_0.append(decomposed_RLWE_ct[1][k] * RGSW_ct[1][k][0])
        sum_ct_1.append(decomposed_RLWE_ct[1][k] * RGSW_ct[1][k][1])
    return (sum(sum_ct_0), sum(sum_ct_1))


"""
RLWE_prime-to-RGSW Switch
"""
# create RGSW ct = ( RLWE_prime(sk*m), RLWE_prime(m) )
def switch_RLWE_prime_to_RGSW(RLWE_prime_m, RLWE_prime_sk_square, console_log=True):
    RLWE_prime_skm = []
    for k in range(RGSW_DECOMP_LENGTH):
        # for each RLWE_i in RLWE_prime we do...
        a, b = RLWE_prime_m[k]

        decomposed_a = RGSW_decompose_polynomial_into_base(a)
        if console_log:
            print(f'RLWE_prime_ct is {decomposed_a}')

        sum_ct_0 = []
        sum_ct_1 = []
        for i in range(RGSW_DECOMP_LENGTH):
            # a * RGSW[0]
            sum_ct_0.append(decomposed_a[i] * RLWE_prime_sk_square[i][0])
            sum_ct_1.append(decomposed_a[i] * RLWE_prime_sk_square[i][1])

        first_summand = (sum(sum_ct_0), sum(sum_ct_1))
        RLWE_skm_vk = first_summand[0] + b, first_summand[1]
        RLWE_prime_skm.append(RLWE_skm_vk)

    return (RLWE_prime_skm, RLWE_prime_m)


"""
LWE-to-RGSW-Switch
"""
# encrypt all needed LWE cts
def LWE_prime_encrypt(secret_key, message, rng=None, console_log=True):
    gadget_vector = RGSW_recompose_with_gadget()

    ct = []
    for k in range(RGSW_DECOMP_LENGTH):
        # encoded_message = encode_message(RGSW_message)
        gadget_message = gadget_vector[k] * message
        if console_log:
            print(f'The message to encrypt is ({gadget_vector[k]})*({message})={gadget_message}')
        if rng:
            a = rng.integers(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION, dtype=np.int64)
        else:
            a = np.random.randint(0, q_CIPHERTEXT_MODULUS, n_LATTICE_DIMENSION)
        error = get_LWE_error()
        LWE_ct = (a, (-a.dot(secret_key) + error + gadget_message) % q_CIPHERTEXT_MODULUS)
        if rng:
            ct.append(LWE_ct[1])
        else:
            ct.append(LWE_ct)
    return ct


# convert all LWEs to constant-coefficient-only RLWEs
def LWE_to_RLWE(LWE_ct, automorphism_keys, seed_for_auto_keys=True, RLWE_secret_key=None, console_log=True):
    LWE_a = LWE_ct[0]
    LWE_b = LWE_ct[1]

    pre_RLWE_ct = (vector_to_polynomial(LWE_a, console_log=console_log), Rq(LWE_b))
    if console_log:
        print(f'RLWE with wrong coefficients of degree>0 is {pre_RLWE_ct}')

    # test if the switch is correct
    if RLWE_secret_key:
        switched_decrypted_message = RLWE_decrypt(pre_RLWE_ct, RLWE_secret_key, console_log=console_log)
        if console_log:
            print(f'Switched decrypted_message is {switched_decrypted_message}')

    # set all other coefficients to 0 via automorphism
    RLWE_ct = evaluate_trace(pre_RLWE_ct, automorphism_keys, seed_for_auto_keys=seed_for_auto_keys, console_log=False)
    return RLWE_ct


"""
RLWE to plaintext polynomial multiplication
"""
# multiply RLWEs to DBs
def multiply_RLWEs_to_clusters(RLWE_s, db, console_log=True):
    assert (DOCS_IN_CLUSTER_SPLIT == n_LATTICE_DIMENSION)  # The rows in the cluster matrix must have the same length as the ciphertext polynomials

    clusters_scoring_cts = []
    for cluster in db:
        if console_log:
            print(f'The cluster is {cluster}')
        sum_polynomial_ct0 = []
        sum_polynomial_ct1 = []
        for i, poly_li in enumerate(db[cluster]):
            # lift poly_li from ZZp to ZZq
            poly_li = Rq([coeff for coeff in poly_li.list()])
            ct_li = RLWE_s[i]

            # multiplication
            sum_polynomial_ct0.append(poly_li * ct_li[0])
            sum_polynomial_ct1.append(poly_li * ct_li[1])
        scoring_polynomial_ct = (sum(sum_polynomial_ct0), sum(sum_polynomial_ct1))
        if console_log:
            print(f'The scoring ciphertext is {scoring_polynomial_ct}')
        clusters_scoring_cts.append(scoring_polynomial_ct)
    return clusters_scoring_cts
