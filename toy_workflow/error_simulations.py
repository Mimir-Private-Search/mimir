"""
In this file I wanted to derive the probability functions for the resulting error in the ciphertexts in our protocol.
Therefor I tried to calculate th distributions step by step, and then compare them to a large number of samples.

Unfortunately, state now, the distributions of the RLWE_additions and the trace_eval are not precise, and I don't know why.
Another open task, is including the error caused by the encoding of the plaintext, by scaling it into the ciphertext space.
This error has linear effect, during the trace_eval, and is bounded by e < (0.5)*N.
"""

import os
from math import ceil, log, gcd
from collections import defaultdict

from sage.all import *

import numpy as np
from decimal import Decimal, getcontext

from toy_workflow.crypto import expand_public_key_from_seed, encode_message, LWE_encrypt, LWE_decrypt, \
    get_LWE_secret_key, get_LWE_error, tao_inverse, vector_to_polynomial, \
    RLWE_decrypt, get_RLWE_secret_key, RLWE_encrypt, get_KSK, KeySwitch, generate_automorphism_keys, evaluate_trace, \
    get_automorphism, get_automorphism_key, evaluate_automorphism
from toy_workflow.probability_distributions import plot_pmf, pmf_product, convolve_pmfs, \
    verify_error_distribution_against_samples, verify_error_distribution_samples_against_gaussian
from toy_workflow.parameters import n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS, PLAINTEXT_MODULUS, LAMBDA, LAMBDA_BYTES, \
    LARGEST_EMBEDDING_ELEMENT_VALUE, SMALLEST_EMBEDDING_ELEMENT_VALUE, l_EMBEDDING_DIM, sigma_STANDARD_DEV, \
    Delta_ENCODING_FACTOR, KS_DECOMP_BASE, DECIMAL_PRECISION, KS_DECOMP_LENGTH

getcontext().prec = DECIMAL_PRECISION


print(f'The LWE Params are: n={n_LATTICE_DIMENSION}, q={q_CIPHERTEXT_MODULUS}, p={PLAINTEXT_MODULUS}, lambda={LAMBDA}')
# instantiate the polynomials rings
Rx = PolynomialRing(Integers(q_CIPHERTEXT_MODULUS), 'x')
x = Rx.gen()
f = x**n_LATTICE_DIMENSION + 1
Rq = Rx.quotient(f, 'a')

"""
LWE Encryption
"""
def sample_LWE_error():
    # simulation
    num_sim = 10000
    noise = []
    for i in range(num_sim):
        seed_public_key = os.urandom(LAMBDA_BYTES)
        A_public_key = expand_public_key_from_seed(seed_public_key)
        s_secret_key = get_LWE_secret_key()

        # create LWE ciphertext
        #dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1,
        #                                    size=l_EMBEDDING_DIM)
        dummy_embedding = np.random.randint(0, PLAINTEXT_MODULUS, size=l_EMBEDDING_DIM)
        message = dummy_embedding % PLAINTEXT_MODULUS

        # encrypt
        ciphertext = LWE_encrypt(message, s_secret_key, seed_public_key, log=False)

        # decrypt LWE
        decrypted_message, noisy_message = LWE_decrypt(ciphertext, s_secret_key, return_noisy_message=True, log=False)
        assert ((message == decrypted_message).all())
        noise_scalar = noisy_message - encode_message(message)
        normalized_noise = ((noise_scalar + q_CIPHERTEXT_MODULUS// 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, normalized_noise])

    print(f'The list of {l_EMBEDDING_DIM*num_sim}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return noise


def decimal_erf(x: Decimal) -> Decimal:
    """
    High-precision erf(x) using a Taylor expansion.
    Converges rapidly for |x| <= ~5, which is sufficient here.
    """
    getcontext().prec += 10  # guard digits

    term = x
    result = x
    x2 = x * x
    n = 1

    while True:
        term *= -x2 / Decimal(n)
        delta = term / Decimal(2 * n + 1)
        old = result
        result += delta
        if result == old:
            break
        n += 1

    getcontext().prec -= 10
    return (Decimal(2) / Decimal("1.7724538509055160272981674833411")) * result


def decimal_normal_cdf(x: Decimal) -> Decimal:
    return Decimal("0.5") * (Decimal(1) + decimal_erf(x / Decimal(2).sqrt()))


def LWE_error_distribution(plot=False):
    # Discrete support
    #Xi_error = np.arange(
    #    -int(q_CIPHERTEXT_MODULUS // 2),
    #    int(ceil(q_CIPHERTEXT_MODULUS / 2))
    #)
    tail_cut = 10
    sigma = Decimal(sigma_STANDARD_DEV)

    max_k = int(ceil(tail_cut * float(sigma)))
    Xi_error = np.arange(-max_k, max_k + 1)

    pmf = []
    for k in Xi_error:
        k = Decimal(int(k))
        if sigma_STANDARD_DEV == 0:
            p = Decimal(1)
        else:
            p = (
                    decimal_normal_cdf((k + Decimal("0.5")) / sigma)
                    - decimal_normal_cdf((k - Decimal("0.5")) / sigma)
            )
        pmf.append(p)

    # Normalize (important with finite tails)
    Z = sum(pmf)
    pmf = [p / Z for p in pmf]
    if plot:
        plot_pmf(pmf, Xi_error)
    return Xi_error, pmf

#LWE_decryption_noise = sample_LWE_error()
#Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=True)
#verify_error_distribution_against_samples(LWE_decryption_noise, Xi_LWE_error, PMF_LWE_error)
#exit()


"""
Decryption of LWE as RLWE
"""
def sample_preRLWE_error():
    # simulation
    num_sim = 1000
    constant_coefficient_noise = []
    noise = []
    for i in range(num_sim):
        s_LWE = get_LWE_secret_key() % q_CIPHERTEXT_MODULUS
        print(f'The secret key is {s_LWE}')
        a_LWE = np.random.randint(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        print(f'The a is {a_LWE}')
        error_LWE = get_LWE_error()
        print(f'The error is {error_LWE}')

        # encrypt LWE
        #message = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1) % PLAINTEXT_MODULUS
        message = np.random.randint(0, PLAINTEXT_MODULUS)
        encoded_message = np.round(Delta_ENCODING_FACTOR * message).astype(int)
        print(f'The encoded message is {encoded_message}')
        ct_LWE = (a_LWE, (-a_LWE.dot(s_LWE) + error_LWE + encoded_message) % q_CIPHERTEXT_MODULUS)
        print(f'The ciphertext is {ct_LWE}')

        # convert LWE key into RLWE key
        s_RLWE = tao_inverse(vector_to_polynomial(s_LWE))
        print(f'Original secret key s_LWE = {s_LWE}')
        print(f'Original secret key s_LWE as polynomial s_RLWE = {s_RLWE}')

        # switch ciphertext to RLWE
        ct_RLWE = (vector_to_polynomial(a_LWE), Rq(ct_LWE[1]))
        print(f'The RLWE ciphertext is {ct_RLWE}')

        decrypted_message, noisy_message = RLWE_decrypt(ct_RLWE, s_RLWE, return_noisy_message=True, log=True)
        print(f'The decrypted message is {decrypted_message}')
        assert (message == RLWE_decrypt(ct_RLWE, s_RLWE)[0])
        constant_noise = noisy_message[0] - encoded_message
        normalized_constant_noise = ((int(constant_noise) + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        constant_coefficient_noise = np.concatenate([constant_coefficient_noise, [normalized_constant_noise]])
        noise_scalars = np.array([int(i) for i in noisy_message]) - np.concatenate([[encoded_message], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])
        normalized_noise = ((noise_scalars + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, normalized_noise])

    print(f'The list of {num_sim}=={len(constant_coefficient_noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{constant_coefficient_noise}')
    print(f'The list of {num_sim*n_LATTICE_DIMENSION}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return constant_coefficient_noise, noise

#pre_RLWE_constant_coefficient_noise, pre_RLWE_noise = sample_preRLWE_error()
#Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=True)
#verify_error_distribution_against_samples(pre_RLWE_constant_coefficient_noise, Xi_LWE_error, PMF_LWE_error)
#verify_error_distribution_against_samples(pre_RLWE_noise, Xi_LWE_error, PMF_LWE_error)


"""
Key Switching of RLWE cts
"""
def sample_KS_error():
    # simulation
    num_sim = 5000
    noise = []
    for i in range(num_sim):
        #dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=n_LATTICE_DIMENSION)
        dummy_embedding = np.random.randint(0, PLAINTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        message = dummy_embedding % PLAINTEXT_MODULUS
        RLWE_secret_key = get_RLWE_secret_key()

        RLWE_a = Rq.random_element()

        RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a, log=False)

        #decrypted_message = RLWE_decrypt(RLWE_ct, RLWE_secret_key)

        RLWE_secret_key_prime = get_RLWE_secret_key()

        KSK = get_KSK(RLWE_secret_key, RLWE_secret_key_prime)

        switched_RLWE_ct = KeySwitch(KSK, RLWE_ct)

        switched_decrypted_message, noisy_message = RLWE_decrypt(switched_RLWE_ct, RLWE_secret_key_prime, return_noisy_message=True, log=False)
        assert ((message == switched_decrypted_message).all())

        noise_scalars = np.array([int(i) for i in noisy_message - encode_message(message)])
        normalized_noise = ((noise_scalars + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, normalized_noise])

    print(f'The list of {num_sim*n_LATTICE_DIMENSION}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return noise

def get_KS_error_distribution(plot=False):

    # error Distribution of the input ct
    # Distribution of LWE error
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <= sum(PMF_LWE_error) <= 1.000000000001)

    # Distribution of gadget decomposition digit of a being sampled uniform in ZZq
    PMF_gadget_decomp_digit = np.array([ (Decimal(1) / Decimal(KS_DECOMP_BASE)) for _ in range(KS_DECOMP_BASE)])
    Xi_gadget_decomp_digit = np.arange(0, KS_DECOMP_BASE)
    if plot:
        plot_pmf(PMF_gadget_decomp_digit, Xi_gadget_decomp_digit)
    print(f'The sum of the Gadget Decomp PMF is {sum(PMF_gadget_decomp_digit)}')
    assert (0.9999999 <= sum(PMF_gadget_decomp_digit) <= 1)

    # Distribution of product of a decomposition digit of a coefficient of g^{-1}(a_i) and a coefficient of an error e_i <- Chi
    Xi_coeff_prod, PMF_coeff_prod = pmf_product(PMF_gadget_decomp_digit, Xi_gadget_decomp_digit, PMF_LWE_error, Xi_LWE_error)
    #if plot:
    #    plot_pmf(PMF_coeff_prod, Xi_coeff_prod)
    print(f'The sum of the coefficient product PMF is {sum(PMF_coeff_prod)}')
    assert (0.9999999 <= sum(PMF_coeff_prod) <= 1.000000000001)

    # Distribution of the coefficients of the resulting polynomial g^{-1}(a_i)*e_i
    PMF_poly_sum = PMF_coeff_prod
    Xi_poly_sum = Xi_coeff_prod
    print(f"convolution iterations (from {n_LATTICE_DIMENSION - 1} (lattice dimension n = {n_LATTICE_DIMENSION})): ", end="")
    for i in range(n_LATTICE_DIMENSION - 1):
        print(f"{i + 1} ", end="")
        Xi_poly_sum, PMF_poly_sum = convolve_pmfs(PMF_poly_sum, Xi_poly_sum, PMF_coeff_prod, Xi_coeff_prod)
    print("")
    print(f'The sum of the polynomial coefficient PMF is {sum(PMF_poly_sum)}')
    assert (0.9999999 <= sum(PMF_poly_sum) <= 1.00000000001)

    # Distribution of the dot product <g^{-1}(a),e> is the sum of KS_DECOMP_LENGTH such polynomials
    print("Next step is to calculate the effect of the dot product")

    PMF_dot_product_sum = PMF_poly_sum
    Xi_dot_product_sum = Xi_poly_sum
    print(f"convolution iterations (from {KS_DECOMP_LENGTH - 1} (decomposition factor = {KS_DECOMP_LENGTH})): ",
          end="")
    for i in range(KS_DECOMP_LENGTH - 1):
        print(f"{i + 1} ", end="")
        Xi_dot_product_sum, PMF_dot_product_sum = convolve_pmfs(PMF_dot_product_sum, Xi_dot_product_sum, PMF_poly_sum, Xi_poly_sum)
    print("")
    print(f'The sum of the dot product PMF is {sum(PMF_dot_product_sum)}')
    assert (0.09999999 <= sum(PMF_dot_product_sum) <= 1.00000000001)

    return Xi_dot_product_sum, PMF_dot_product_sum


def get_KS_error_distribution2(Xi_starting_error, PMF_starting_error, plot=False):

    # error Distribution of the input ct
    # Distribution of LWE error
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <= sum(PMF_LWE_error) <= 1.000000000001)

    # Distribution of gadget decomposition digit of a being sampled uniform in ZZq
    PMF_gadget_decomp_digit = np.array([ (Decimal(1) / Decimal(KS_DECOMP_BASE)) for _ in range(KS_DECOMP_BASE)])
    Xi_gadget_decomp_digit = np.arange(0, KS_DECOMP_BASE)
    if plot:
        plot_pmf(PMF_gadget_decomp_digit, Xi_gadget_decomp_digit)
    print(f'The sum of the Gadget Decomp PMF is {sum(PMF_gadget_decomp_digit)}')
    assert (0.9999999 <= sum(PMF_gadget_decomp_digit) <= 1)

    # Distribution of product of a decomposition digit of a coefficient of g^{-1}(a_i) and a coefficient of an error e_i <- Chi
    Xi_coeff_prod, PMF_coeff_prod = pmf_product(PMF_gadget_decomp_digit, Xi_gadget_decomp_digit, PMF_LWE_error, Xi_LWE_error)
    if plot:
        plot_pmf(PMF_coeff_prod, Xi_coeff_prod)
    print(f'The sum of the coefficient product PMF is {sum(PMF_coeff_prod)}')
    assert (0.9999999 <= sum(PMF_coeff_prod) <= 1.000000000001)

    # Distribution of the coefficients of the resulting polynomial g^{-1}(a_i)*e_i
    PMF_poly_sum = PMF_coeff_prod
    Xi_poly_sum = Xi_coeff_prod
    print(f"convolution iterations (from {n_LATTICE_DIMENSION - 1} (lattice dimension n = {n_LATTICE_DIMENSION})): ", end="")
    for i in range(n_LATTICE_DIMENSION - 1):
        print(f"{i + 1} ", end="")
        Xi_poly_sum, PMF_poly_sum = convolve_pmfs(PMF_poly_sum, Xi_poly_sum, PMF_coeff_prod, Xi_coeff_prod)
    print("")
    print(f'The sum of the polynomial coefficient PMF is {sum(PMF_poly_sum)}')
    assert (0.9999999 <= sum(PMF_poly_sum) <= 1.00000000001)

    # Distribution of the dot product <g^{-1}(a),e> is the sum of KS_DECOMP_LENGTH such polynomials
    PMF_dot_product_sum = PMF_poly_sum
    Xi_dot_product_sum = Xi_poly_sum
    print(f"convolution iterations (from {KS_DECOMP_LENGTH - 1} (decomposition factor = {KS_DECOMP_LENGTH})): ",
          end="")
    for i in range(KS_DECOMP_LENGTH - 1):
        print(f"{i + 1} ", end="")
        Xi_dot_product_sum, PMF_dot_product_sum = convolve_pmfs(PMF_dot_product_sum, Xi_dot_product_sum, PMF_poly_sum, Xi_poly_sum)
    print("")
    print(f'The sum of the dot product PMF is {sum(PMF_dot_product_sum)}')
    assert (0.09999999 <= sum(PMF_dot_product_sum) <= 1.00000000001)

    # Distribution of the original RLWE error and the KS error
    Xi_KS_error, PMF_KS_error = convolve_pmfs(PMF_starting_error, Xi_starting_error, PMF_dot_product_sum, Xi_dot_product_sum)
    if plot:
        plot_pmf(PMF_KS_error, Xi_KS_error)
    print(f'The KSK PMF is {sum(PMF_KS_error)}')
    assert (0.09999999 <= sum(PMF_KS_error) <= 1.00000000001)

    return Xi_KS_error, PMF_KS_error


def KS_error_distribution(plot=False):

    # Distribution of LWE error
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <=  sum(PMF_LWE_error) <= 1.00000000001)

    Xi_KS_error, PMF_KS_error = get_KS_error_distribution(plot=False)

    # Distribution of the original RLWE error and the KS error
    Xi_KS_ct_error, PMF_KS_ct_error = convolve_pmfs(PMF_LWE_error, Xi_LWE_error, PMF_KS_error, Xi_KS_error)
    if plot:
        plot_pmf(PMF_KS_ct_error, Xi_KS_ct_error)
    print(f'The KSK PMF is {sum(PMF_KS_ct_error)}')
    assert (0.09999999 <= sum(PMF_KS_ct_error) <= 1.00000000001)

    return Xi_KS_ct_error, PMF_KS_ct_error

#KS_noise = sample_KS_error()
#Xi_KS_error, PMF_KS_error = KS_error_distribution(plot=True)
#verify_error_distribution_against_samples(KS_noise, Xi_KS_error, PMF_KS_error)


"""
Automorphisms on RLWE cts
"""
def sample_automorphism_error():
    # simulation
    num_sim = 500000
    constant_coefficient_noise = []
    noise = []
    for i in range(num_sim):
        #dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1,
        #                                    size=n_LATTICE_DIMENSION)
        dummy_embedding = np.random.randint(0, PLAINTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        message = dummy_embedding % PLAINTEXT_MODULUS
        print(f'The message is {message}')
        RLWE_secret_key = get_RLWE_secret_key()
        print(f'RLWE secret key is {RLWE_secret_key}')

        RLWE_a = Rq.random_element()
        print(f'RLWE public a is {RLWE_a}')

        RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
        print(f'RLWE_ct is {RLWE_ct}')

        # test if decryption is correct
        print(f'The decrypted ct is {RLWE_decrypt(RLWE_ct, RLWE_secret_key)}')

        auto_degree = 2 * np.random.randint(0, n_LATTICE_DIMENSION) + 1

        tau_d = get_automorphism(auto_degree)
        encoded_message = encode_message(message)
        message_polynomial = Rq([e for e in encoded_message])
        print(f'tau_d(encoded_message) is {tau_d(message_polynomial)}, as vector {tau_d(message_polynomial).list()}')

        auto_key = get_automorphism_key(auto_degree, RLWE_secret_key)

        evaluated_ct = evaluate_automorphism(RLWE_ct, auto_degree, auto_key)
        print(f'evaluated_ct is {evaluated_ct}')

        decrypted_message, noisy_message = RLWE_decrypt(evaluated_ct, RLWE_secret_key, return_noisy_message=True)
        print(f'The decrypted message is {decrypted_message}')
        assert ((tau_d(message_polynomial).list() == encode_message(np.array(decrypted_message))).all())
        noise_scalars = np.array([ int(i) for i in noisy_message - encode_message(np.array(decrypted_message)) ], dtype=int)
        normalized_noise = ((noise_scalars + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, normalized_noise])

    print(
        f'The list of {num_sim * n_LATTICE_DIMENSION}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return noise


def automorphism_error_distribution(plot=False):

    # I guess the error distribution of each coefficient stays the same, as the values are permuted, and nothing more
    # But because of the key switching the error increases by one KS operation

    # Distribution of LWE error before and after permutation
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <=  sum(PMF_LWE_error) <= 1)

    # Key Switching
    Xi_eval_auto, PMF_eval_auto = get_KS_error_distribution(Xi_LWE_error, PMF_LWE_error, plot=plot)

    if plot:
        plot_pmf(PMF_eval_auto, Xi_eval_auto)
    print(f'The KSK PMF is {sum(PMF_eval_auto)}')
    assert (0.09999999 <= sum(PMF_eval_auto) <= 1.00000000001)

    return Xi_eval_auto, PMF_eval_auto

#automorphism_noise = sample_automorphism_error()
#Xi_automorphism_error, PMF_automorphism_error = automorphism_error_distribution(plot=True)
#verify_error_distribution_against_samples(automorphism_noise, Xi_automorphism_error, PMF_automorphism_error)
#exit()

"""
Addition of RLWE cts
"""
def sample_RLWE_addition_error():
    # simulation
    num_sim = 10000
    noise = []
    for i in range(num_sim):
        #dummy_embedding_1 = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=n_LATTICE_DIMENSION)
        dummy_embedding_1 = np.random.randint(0, PLAINTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        #dummy_embedding_2 = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=n_LATTICE_DIMENSION)
        dummy_embedding_2 = np.random.randint(0, PLAINTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        message_1 = dummy_embedding_1 % PLAINTEXT_MODULUS
        message_2 = dummy_embedding_2 % PLAINTEXT_MODULUS
        print(f'The message 1 is {message_1}')
        print(f'The message 2 is {message_2}')

        RLWE_secret_key = get_RLWE_secret_key()
        print(f'RLWE secret key is {RLWE_secret_key}')

        RLWE_a_1 = Rq.random_element()
        print(f'RLWE public a is {RLWE_a_1}')

        RLWE_ct_1 = RLWE_encrypt(message_1, RLWE_secret_key, RLWE_a_1)
        print(f'RLWE_ct is {RLWE_ct_1}')

        # add the ciphertexts
        correct_sum = message_1
        RLWE_sum = (RLWE_ct_1[0], RLWE_ct_1[1])
        for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
            correct_sum = (correct_sum + correct_sum) % PLAINTEXT_MODULUS
            RLWE_sum = (RLWE_sum[0] + RLWE_sum[0], RLWE_sum[1] + RLWE_sum[1])

        # test if decryption is correct
        decrypted_message, noisy_message = RLWE_decrypt(RLWE_sum, RLWE_secret_key, return_noisy_message=True)
        print(f'The noisy message is {decrypted_message}')
        print(f'The decrypted message is {decrypted_message}')
        assert ((decrypted_message == correct_sum).all())

        noise_scalars = np.array([int(i) for i in noisy_message - encode_message(correct_sum)], dtype=int)
        normalized_noise = ((noise_scalars + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, normalized_noise])

    print(
        f'The list of {num_sim * n_LATTICE_DIMENSION}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return noise


def apply_deterministic_bound(Xi, PMF, B):
    """
    Incorporate a deterministic error bounded by [-B, B]
    in a worst-case (adversarial) sense.
    """
    pmf_dict = dict(zip(Xi, PMF))
    new_pmf = defaultdict(float)

    for x, p in pmf_dict.items():
        for shift in range(-B, B + 1):
            new_pmf[x + shift] = max(new_pmf[x + shift], p)

    # Normalize conservatively
    Z = sum(new_pmf.values())
    for k in new_pmf:
        new_pmf[k] /= Z

    Xi_new = np.array(sorted(new_pmf.keys()))
    PMF_new = np.array([new_pmf[x] for x in Xi_new])

    return Xi_new, PMF_new


def RLWE_addition_error_distribution(plot=False):

    # Distribution of LWE error
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <=  sum(PMF_LWE_error) <= 1)

    Xi_ct_sum, PMF_ct_sum = Xi_LWE_error, PMF_LWE_error
    for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
        print(f'Recursive Addition {k} out of {log(n_LATTICE_DIMENSION, 2)-1}')
        # Xi_ct_sum, PMF_ct_sum = convolve_pmfs(PMF_ct_sum, Xi_ct_sum, PMF_LWE_error, Xi_LWE_error)
        Xi_ct_sum, PMF_ct_sum = convolve_pmfs(PMF_ct_sum, Xi_ct_sum, PMF_ct_sum, Xi_ct_sum)

    """if q_CIPHERTEXT_MODULUS % PLAINTEXT_MODULUS != 0:
        # we assume the rounding error for all to be bounded by 0.5
        Xi_encoding_error = np.array([-1, 0, 1])
        prob_no_encoding_error = Decimal(1)/Decimal(PLAINTEXT_MODULUS)
        worst_case_encoding_error = (Decimal(1) - prob_no_encoding_error) / Decimal(2)
        PMF_encoding_error = np.array([worst_case_encoding_error, prob_no_encoding_error, worst_case_encoding_error])
        print(f'The sum of the PMF encoding error is {sum(PMF_encoding_error)}')
        assert(0.99999999999999 <= sum(PMF_encoding_error) <= 1.00000000000000000001)
        if plot:
            plot_pmf(PMF_encoding_error, Xi_encoding_error)

        for k in range(1, int(log(n_LATTICE_DIMENSION, 2))):
            print(f'Recursive Addition {k} out of {log(n_LATTICE_DIMENSION, 2) - 1}')
            Xi_ct_sum, PMF_ct_sum = convolve_pmfs(PMF_encoding_error, Xi_encoding_error, PMF_encoding_error, Xi_encoding_error)

        Xi_ct_sum, PMF_ct_sum = convolve_pmfs(PMF_ct_sum, Xi_ct_sum, PMF_encoding_error, Xi_encoding_error)"""

    # The error caused by the scaled encoding from ZZp to ZZq is upper bounded by round( (0.5)*2**(log_2(n)) )
    B = int(round(0.5 * n_LATTICE_DIMENSION))
    Xi_ct_sum, PMF_ct_sum = apply_deterministic_bound(
        Xi_ct_sum,
        PMF_ct_sum,
        B
    )

    if plot:
        plot_pmf(PMF_ct_sum, Xi_ct_sum)
    print(f'The Addition PMF is {sum(PMF_ct_sum)}')
    assert (0.9999999 <= sum(PMF_ct_sum) <= 1.00000000000001)

    return Xi_ct_sum, PMF_ct_sum

#addition_noise = sample_RLWE_addition_error()
#Xi_addition_error, PMF_addition_error = RLWE_addition_error_distribution(plot=True)
#verify_error_distribution_against_samples(addition_noise, Xi_addition_error, PMF_addition_error)
#exit()


"""
Logarithmic Trace Evaluation with normalization
"""
def sample_trace_eval_error():
    # simulation
    num_sim = 20000
    constant_coefficient_noise = []
    noise = []
    for i in range(num_sim):
        #dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=n_LATTICE_DIMENSION)
        dummy_embedding = np.random.randint(0, PLAINTEXT_MODULUS, size=n_LATTICE_DIMENSION)
        message = dummy_embedding % PLAINTEXT_MODULUS
        #print(f'The message is {message}')
        RLWE_secret_key = get_RLWE_secret_key()
        #print(f'RLWE secret key is {RLWE_secret_key}')

        RLWE_a = Rq.random_element()
        #print(f'RLWE public a is {RLWE_a}')

        RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a, log=False)
        #print(f'RLWE_ct is {RLWE_ct}')

        # test if decryption is correct
        #print(f'The decrypted ct is {RLWE_decrypt(RLWE_ct, RLWE_secret_key)}')

        # scale with inverse of trace scaling factor (does not make a difference if before or after ( (delta*inverse)*2**log(n) == (delta*2**log(n)) * inverse
        #trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, PLAINTEXT_MODULUS)
        trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
        #print(
        #    f'The inverse ({n_LATTICE_DIMENSION} in ZZ_{PLAINTEXT_MODULUS}) of the scaling factor during trace evaluation is {trace_scaling_factor_inverse}')
        RLWE_ct = (RLWE_ct[0] * trace_scaling_factor_inverse, RLWE_ct[1] * trace_scaling_factor_inverse)

        auto_keys = generate_automorphism_keys(RLWE_secret_key)

        sum_ct = [RLWE_ct[0], RLWE_ct[1]]
        for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
            d = pow(2, log(n_LATTICE_DIMENSION, 2) - (k + 1) + 1) + 1
            assert (gcd(d, 2 * n_LATTICE_DIMENSION) == 1)
            #print(f'Evaluating tau_{d}...')
            auto_key = auto_keys[k]
            evaluated_ct = evaluate_automorphism(sum_ct, d, auto_key)
            # print(f'tao_{d}(message) = {RLWE_decrypt(evaluated_ct, RLWE_secret_key)}')
            sum_ct[0] = sum_ct[0] + evaluated_ct[0]
            sum_ct[1] = sum_ct[1] + evaluated_ct[1]
            #print(f'The sum_ct is {sum_ct}')
            #if RLWE_secret_key is not None:
            #    decrypted_message = RLWE_decrypt(sum_ct, RLWE_secret_key)
            #    #print(f'The decrypted message is {decrypted_message}')

        decrypted_message, noisy_message = RLWE_decrypt(sum_ct, RLWE_secret_key, return_noisy_message=True, log=False)
        #print(f'The original message is {message}')
        #print(f'The decrypted message is {decrypted_message}')
        #print(f'It should be {np.concatenate([[(message[0]*n_LATTICE_DIMENSION) % PLAINTEXT_MODULUS], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])}')
        #print(
        #    f'The first coefficient is added 2*log_2(n) = 2*log_2({n_LATTICE_DIMENSION}) = {2 * int(log(n_LATTICE_DIMENSION, 2))} times')
        #assert (
        #    (decrypted_message == np.concatenate([[message[0]*n_LATTICE_DIMENSION % PLAINTEXT_MODULUS], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())
        assert ((decrypted_message == np.concatenate([[message[0]], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())

        noise_scalars = np.array([int(i) for i in noisy_message - encode_message(np.concatenate([[message[0]*n_LATTICE_DIMENSION % PLAINTEXT_MODULUS], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)]))])[1]
        normalized_noise = ((noise_scalars + q_CIPHERTEXT_MODULUS // 2) % q_CIPHERTEXT_MODULUS) - q_CIPHERTEXT_MODULUS // 2
        noise = np.concatenate([noise, [normalized_noise]])

    print(f'The list of {num_sim*n_LATTICE_DIMENSION}=={len(noise)} sampled noise during LWE encryption with sigma={sigma_STANDARD_DEV} is:\n{noise}')
    return noise


def trace_eval_error_distribution(plot=False):

    # 1. step: D_LWE + KS(D_LWE)
    # 2. step: (D_LWE + KS(D_LWE)) + KS(D_LWE + KS(D_LWE))
    # 3. step:  ...

    # Distribution of LWE error
    Xi_LWE_error, PMF_LWE_error = LWE_error_distribution(plot=plot)
    print(f'The sum of the LWE PMF is {sum(PMF_LWE_error)}')
    assert (0.9999999 <=  sum(PMF_LWE_error) <= 1)

    # Scaling the initial error by the inverse
    #trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
    #Xi_scaling = np.array([trace_scaling_factor_inverse])
    #PMF_scaling = np.array([Decimal(1)])
    #Xi_original_error, PMF_original_error = pmf_product(PMF_LWE_error, Xi_LWE_error, PMF_scaling, Xi_scaling)
    #print(f'The sum of the initial error is {sum(PMF_original_error)}')
    #assert (0.9999999 <= sum(PMF_original_error) <= 1)

    # Distribution of KS error
    Xi_eval_auto, PMF_eval_auto = get_KS_error_distribution()
    print(f'The sum of the KS PMF is {sum(PMF_eval_auto)}')
    assert (0.9999999 <= sum(PMF_eval_auto) <= 1)

    # starting recursion
    Xi_ct, PMF_ct = Xi_LWE_error, PMF_LWE_error
    for k in range(0, int(log(n_LATTICE_DIMENSION, 2))):
        print(f'Automorphism {k} out of {log(n_LATTICE_DIMENSION, 2)-1}')
        print(f'Calculating the level-{k} KS-error distribution...')
        print(f'Convolving the level-{k} error distribution with the level-{k} KS-error distribution...')
        Xi_switched_ct, PMF_switched_ct = convolve_pmfs(PMF_ct, Xi_ct, PMF_eval_auto, Xi_eval_auto)
        Xi_ct, PMF_ct = convolve_pmfs(PMF_ct, Xi_ct, PMF_switched_ct, Xi_switched_ct)

    if plot:
        plot_pmf(PMF_ct, Xi_ct)
    print(f'The TraceEval PMF is {sum(PMF_ct)}')
    assert (0.09999999 <= sum(PMF_ct) <= 1.00000000001)

    return Xi_ct, PMF_ct

trace_eval_noise = sample_trace_eval_error()
Xi_trace_eval_error, PMF_trace_eval_error = trace_eval_error_distribution(plot=True)
verify_error_distribution_against_samples(trace_eval_noise, Xi_trace_eval_error, PMF_trace_eval_error)
#verify_error_distribution_samples_against_gaussian(trace_eval_noise, 152)
exit()

""" 
This is the best I get at the moment. Using the parameters it runs for ~10 min

PLAINTEXT_MODULUS = 3 # Run function get_probabilistic_pt_bound to get the needed modulus for the desired DFR
n_LATTICE_DIMENSION = 16 # must be a power of 2
q_CIPHERTEXT_MODULUS = 10013
sigma_STANDARD_DEV = 1.0
"""