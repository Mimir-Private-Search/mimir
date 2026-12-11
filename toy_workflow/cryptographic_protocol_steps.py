"""
This file does step by step, the needed cryptographic building blocks for the scoring retrieval

1. LWE encryptions
2. Gadget Decomposition
3. Simple RLWE Key Switching
4. Decrypting LWE ct as RLWE ct (converts LWE secret into RLWe secret, and the constant coefficient contains the LWE message)
5. Key Switching of LWE ct to RLWE ct with new RLWE secret key
6. Automorphism Evaluation of RLWE ct
7. Scalar multiplication of RLWE ct
8. Naive Evaluation of the Field Trace
9. Loarithmic/Recursive Evaluation of the Field Trace (and normalization of the result by multiplying with the inverse)
10. Encryption of Embedding vectors with LWe, and Switching them to valid RLWE cts for multiplication with Database

"""
import os
from math import gcd, log

import numpy as np

from sage.all import *

from toy_workflow.crypto import get_LWE_secret_key, LWE_encrypt, LWE_decrypt, decompose_into_base, \
    recompose_with_gadget, get_LWE_error, tao_inverse, vector_to_polynomial, get_RLWE_secret_key, get_KSK, \
    encode_message, RLWE_decrypt, KeySwitch, get_automorphism, get_automorphism_key, \
    evaluate_automorphism, generate_automorphism_keys, evaluate_trace, RLWE_encrypt, expand_public_key_from_seed, \
    quantize_to_plaintext_space, RLWE_prime_encrypt, \
    RGSW_recompose_with_gadget, RGSW_decompose_polynomial_into_base, multiply_RLWE_RGSW, LWE_to_RLWE, \
    switch_RLWE_prime_to_RGSW, LWE_prime_encrypt, expand_automorphism_keys, \
    multiply_RLWEs_to_clusters
from toy_workflow.embedding_db import create_emb_db
from toy_workflow.parameters import LAMBDA_BYTES, SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE, \
    l_EMBEDDING_DIM, PLAINTEXT_MODULUS, q_CIPHERTEXT_MODULUS, KS_DECOMP_LENGTH, KS_DECOMP_BASE, n_LATTICE_DIMENSION, \
    Delta_ENCODING_FACTOR, RGSW_DECOMP_LENGTH, DOCS_IN_CLUSTER, C_NUM_CLUSTERS

# Sage polynomial ring
Rx = PolynomialRing(Integers(q_CIPHERTEXT_MODULUS), 'x')
x = Rx.gen()
f = x ** n_LATTICE_DIMENSION + 1
Rq = Rx.quotient(f, 'a')
a = Rq.gen()  # For automorphisms

print('\n-------- Simple LWE Decryption --------- \n')

seed_public_key = os.urandom(LAMBDA_BYTES)
print(f'The seed to generate the public key is {LAMBDA_BYTES} bytes long')

s_secret_key = get_LWE_secret_key()
print(f'The secret key has length {len(s_secret_key)}, s_secret_key={s_secret_key}')

# create LWE ciphertext
dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1,
                                    size=l_EMBEDDING_DIM)
print(f'The dummy embedding is {dummy_embedding}')
message = dummy_embedding % PLAINTEXT_MODULUS
print(f'The message is {message}')

# encrypt
ciphertext = LWE_encrypt(message, s_secret_key, seed_public_key)
print(f'The ciphertext is {ciphertext}')

# decrypt LWE
decrypted_message = LWE_decrypt(ciphertext, s_secret_key)
print(f'The decrypted message is {decrypted_message}')
# shift to embedding space
decrypted_embedding = ((decrypted_message + PLAINTEXT_MODULUS // 2) % PLAINTEXT_MODULUS) - PLAINTEXT_MODULUS // 2
print(f'The decrypted embedding is {decrypted_embedding}\n')
assert ((message == decrypted_message).all())

print('\n-------- Gadget Decomposition --------- \n')

test_int = np.random.randint(0, q_CIPHERTEXT_MODULUS)
print(f"For module q = {q_CIPHERTEXT_MODULUS}, we chose binary decomposition length l={KS_DECOMP_LENGTH}")
print(
    f"We decompose numbers into the base {KS_DECOMP_BASE} with decompose_into_base(): Example for x = {test_int} => {decompose_into_base(test_int)}")
print(f"For Recomposition we use the gadget vector g = {recompose_with_gadget()}")
print(
    f"The dot product of g and g_inv(x) results in x: Example x = {test_int} = {np.array(recompose_with_gadget()).dot(np.array(decompose_into_base(test_int)).transpose())}")
assert (test_int == np.array(recompose_with_gadget()).dot(np.array(decompose_into_base(test_int)).transpose()))

print('\n-------- Simple RLWE Key Switching --------- \n')

message = np.ones(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
print(f'The message is {message}')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

decrypted_message = RLWE_decrypt(RLWE_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}')

RLWE_secret_key_prime = get_RLWE_secret_key()
print(f'RLWE secret key prime is {RLWE_secret_key_prime}')

KS = get_KSK(RLWE_secret_key, RLWE_secret_key_prime)
print(f'The KSK is {KS}')

switched_RLWE_ct = KeySwitch(KS, RLWE_ct)
print(f'Switched RLWE is {switched_RLWE_ct}')

switched_decrypted_message = RLWE_decrypt(switched_RLWE_ct, RLWE_secret_key_prime)
print(f'Switched decrypted_message is {switched_decrypted_message}')
assert ((message == switched_decrypted_message).all())

print('\n-------- Conversion of ciphertext from LWE to kind-of RLWE ciphertext (First step of LWE-to-LWE) --------- \n')

# generate LWE keys
s_LWE = get_LWE_secret_key() % q_CIPHERTEXT_MODULUS
print(f'The LWE secret key is {s_LWE}')
a_LWE = np.random.randint(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION)
print(f'The LWE public key is {a_LWE}')
error_LWE = get_LWE_error()
print(f'The LWE error is {error_LWE}')

# encrypt LWE
message = 1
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
print(f'Decryption with RLWE secret key results in {RLWE_decrypt(ct_RLWE, s_RLWE)}')
assert (message == RLWE_decrypt(ct_RLWE, s_RLWE)[0])

print('\n-------- Key Switching of kind-of RLWE ciphertext (Second step of LWE-to-LWE) --------- \n')

# Key Switching
s_prime = get_RLWE_secret_key()
print(f'The switching secret key has degree {len(s_prime.list()) - 1}, s_prime={s_prime}')

# create KSK
KS = get_KSK(s_RLWE, s_prime)
print(f"The Key Switching Key KS consists of two l={KS_DECOMP_LENGTH}-dimensional vectors of polynomials: KS = {KS}")

switched_RLWE_ct = KeySwitch(KS, ct_RLWE)
print(f'Switched RLWE is {switched_RLWE_ct}')

switched_decrypted_message = RLWE_decrypt(switched_RLWE_ct, s_prime)
print(f'Switched decrypted_message is {switched_decrypted_message}')

print(f'The encrypted message was m={message}')
print(f'The decrypted message is {switched_decrypted_message[0]}')
assert (message == switched_decrypted_message[0])

print('\n-------- Evaluate simple automorphism on RLWE --------- \n')

message = np.ones(n_LATTICE_DIMENSION, dtype=int)  # np.array([0,1,2,2,1,1,1,1])
print(f'The message is {message}')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

auto_degree = 7
tau_d = get_automorphism(auto_degree)
encoded_message = encode_message(message)
message_polynomial = Rq([e for e in encoded_message])
print(f'tau_d(encoded_message) is {tau_d(message_polynomial)}, as vector {tau_d(message_polynomial).list()}')

auto_key = get_automorphism_key(auto_degree, RLWE_secret_key)

evaluated_ct = evaluate_automorphism(RLWE_ct, auto_degree, auto_key)
print(f'evaluated_ct is {evaluated_ct}')

decrypted_message = RLWE_decrypt(evaluated_ct, RLWE_secret_key)
print(f'The decrypted message is {decrypted_message}')
assert ((quantize_to_plaintext_space(np.array([int(i) for i in tau_d(message_polynomial).list()])) == np.array(
    decrypted_message)).all())

print('\n-------- Scalar Multiplication of RLWE ciphertexts --------- \n')

message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 9
print(f'The message is {message}')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

# multiply with scalar
scalar = 10
scaled_ct = ((RLWE_ct[0] * scalar), (RLWE_ct[1] * scalar))

print(f'The decrypted ct is {RLWE_decrypt(scaled_ct, RLWE_secret_key)}')

print('\n-------- Naive evaluation of the field trace on a RLWE ciphertext --------- \n')

message = np.ones(n_LATTICE_DIMENSION)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 1
print(f'The message is {message}')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

print(f'The decrypted ct is {RLWE_decrypt(RLWE_ct, RLWE_secret_key)}')

# scale with inverse of trace scaling factor (does not make a difference if before or after ( (delta*inverse)*2**log(n) == (delta*2**log(n)) * inverse
trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
# trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
print(
    f'The inverse ({n_LATTICE_DIMENSION} in ZZ_{q_CIPHERTEXT_MODULUS}) of the scaling factor during trace evaluation is {trace_scaling_factor_inverse}')
RLWE_ct = (RLWE_ct[0] * trace_scaling_factor_inverse, RLWE_ct[1] * trace_scaling_factor_inverse)

# field trace is the sum of the evaluations of all galois automorphisms
sum_ct = [0, 0]
for d in range(1, 2 * n_LATTICE_DIMENSION + 1, 2):
    assert (gcd(d, 2 * n_LATTICE_DIMENSION) == 1)
    print(f'Evaluating tau_{d}...')
    auto_key = get_automorphism_key(d, RLWE_secret_key)
    evaluated_ct = evaluate_automorphism(RLWE_ct, d, auto_key)
    print(f'tao_{d}(message) = {RLWE_decrypt(evaluated_ct, RLWE_secret_key)}')
    sum_ct[0] = sum_ct[0] + evaluated_ct[0]
    sum_ct[1] = sum_ct[1] + evaluated_ct[1]
    print(f'The sum_ct is {sum_ct}')

print(f'sum_ct is {sum_ct}')
decrypted_message = RLWE_decrypt(sum_ct, RLWE_secret_key)
print(f'The decrypted message is {decrypted_message}')
assert ((decrypted_message == np.concatenate([[message[0]], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())

print('\n-------- Logarithmic evaluation of the field trace on a RLWE ciphertext --------- \n')

message = np.ones(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 4
print(f'The message is {message}')
RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

# test if decryption is correct
print(f'The decrypted ct is {RLWE_decrypt(RLWE_ct, RLWE_secret_key)}')

automorphism_keys = generate_automorphism_keys(RLWE_secret_key)

sum_ct = evaluate_trace(RLWE_ct, automorphism_keys, secret_key=RLWE_secret_key)

decrypted_message = RLWE_decrypt(sum_ct, RLWE_secret_key)
print(f'The decrypted message is {decrypted_message}')
print(f'The first coefficient is added n = {n_LATTICE_DIMENSION} times')
assert ((decrypted_message == np.concatenate(
    [[message[0] % PLAINTEXT_MODULUS], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())

print(
    '\n-------- Logarithmic evaluation of the field trace on a RLWE ciphertext - using a seed for the eval keys --------- \n')

message = np.ones(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 4
print(f'The message is {message}')
RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

# test if decryption is correct
print(f'The decrypted ct is {RLWE_decrypt(RLWE_ct, RLWE_secret_key)}')

seed_auto_keys = os.urandom(LAMBDA_BYTES)
print(f'The seed for the evaluation keys is {seed_auto_keys}')

# create automorphism keys
seed_int = int.from_bytes(seed_auto_keys, "little")
rng = np.random.default_rng(seed_int)
auto_keys = generate_automorphism_keys(RLWE_secret_key, rng_from_seed=rng)
print('automorphism_keys are', auto_keys)

# Server side:
# expand automorphism_keys
expanded_auto_keys = expand_automorphism_keys(auto_keys, seed_auto_keys)

sum_ct = evaluate_trace(RLWE_ct, expanded_auto_keys, seed_for_auto_keys=False, secret_key=RLWE_secret_key)

decrypted_message = RLWE_decrypt(sum_ct, RLWE_secret_key)
print(f'The decrypted message is {decrypted_message}')
print(f'The first coefficient is added n = {n_LATTICE_DIMENSION} times')
assert ((decrypted_message == np.concatenate(
    [[message[0] % PLAINTEXT_MODULUS], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())

print('\n-------- Encrypt RGSW cts --------- \n')
"""
RGSW Gadget Decomposition. The Basis is defined by RGSW_DECOMP_BASE.
"""

RGSW_message = 2  # np.array([1], dtype=int)
print(f'The RGSW_messages are {RGSW_message}')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')

message_skm = RLWE_secret_key * Rq([RGSW_message])
RLWE_prime_skm = RLWE_prime_encrypt(RLWE_secret_key, message_skm)

message_m = Rq([RGSW_message])
RLWE_prime_m = RLWE_prime_encrypt(RLWE_secret_key, message_m)

RGSW = (RLWE_prime_skm, RLWE_prime_m)
print(f'The RGSW is {RGSW}')

"""
Decomposition of RLWE cts into RGSW-Base
"""
print('\n-------- Decompose an RLWE ct --------- \n')

message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 1
# message[2] = 2
print(f'The message is {message}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

decomposed_RLWE_ct = RGSW_decompose_polynomial_into_base(RLWE_ct[0]), RGSW_decompose_polynomial_into_base(RLWE_ct[1])
print(f'RLWE_prime_ct is {decomposed_RLWE_ct}')

# test if decomposition and recomposition are correct
ct_0_sum = []
ct_1_sum = []
gadget = RGSW_recompose_with_gadget()
for k in range(RGSW_DECOMP_LENGTH):
    ct_0_sum.append(decomposed_RLWE_ct[0][k] * gadget[k])
    ct_1_sum.append(decomposed_RLWE_ct[1][k] * gadget[k])

RLWE_ct_reconstructed = (sum(ct_0_sum), sum(ct_1_sum))
print(f'RLWE_ct_reconstructed is {RLWE_ct_reconstructed}')
assert (RLWE_ct == RLWE_ct_reconstructed)

"""
Multiply RGSW to RLWE ct
"""
print('\n-------- RLWE-RGSW-Multiplication --------- \n')

message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 1
# message[2] = 2
print(f'The message is {message}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

RLWE_product_ct = multiply_RLWE_RGSW(RLWE_ct, RGSW)
print(f'RLWE_product_ct is {RLWE_product_ct}')

decrypted_message = RLWE_decrypt(RLWE_product_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}\nIt should be {message % PLAINTEXT_MODULUS} * {RGSW_message}')
assert ((decrypted_message == (message * RGSW_message) % PLAINTEXT_MODULUS).all())

"""
Create RGSW from one RLWE_prime
"""
print('\n-------- RLWE_prime to RGSW Switch --------- \n')

RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key.list()}')

RGSW_message = 1
print(f'RGSW ct is {RGSW_message}')

v_gadget_vector = RGSW_recompose_with_gadget()
print(f'Gadget vector is {v_gadget_vector}')

# encrypt message
polynomial_message = Rq(RGSW_message)
RLWE_prime_m = RLWE_prime_encrypt(RLWE_secret_key, polynomial_message)

# encrypt sk^2
secret_key_square_message = RLWE_secret_key * RLWE_secret_key
RLWE_prime_sk_square = RLWE_prime_encrypt(RLWE_secret_key, secret_key_square_message)

RGSW = switch_RLWE_prime_to_RGSW(RLWE_prime_m, RLWE_prime_sk_square)
print(f'RGSW ct is {RGSW}')

# test if valid RGSW
message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 3
# message[2] = 2
print(f'The message is {message}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

RLWE_product_ct = multiply_RLWE_RGSW(RLWE_ct, RGSW)
print(f'RLWE_product_ct is {RLWE_product_ct}')

decrypted_message = RLWE_decrypt(RLWE_product_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}\nIt should be {message % PLAINTEXT_MODULUS} * {RGSW_message}')
assert ((decrypted_message == (message * RGSW_message) % PLAINTEXT_MODULUS).all())

"""
Switch LWEs to RGSW
"""
print('\n-------- Switching LWEs to RGSW --------- \n')

LWE_secret_key = get_LWE_secret_key()
print(f'LWE secret key is {LWE_secret_key}')

RLWE_secret_key = tao_inverse(vector_to_polynomial(LWE_secret_key))
print(f'RLWE secret key is {RLWE_secret_key.list()}')

RGSW_message = 1
print(f'RGSW ct is {RGSW_message}')

# encrypt message as LWE_prime
LWE_prime_m = LWE_prime_encrypt(LWE_secret_key, RGSW_message)

# encrypt sk^2
secret_key_square_message = RLWE_secret_key * RLWE_secret_key
RLWE_prime_sk_square = RLWE_prime_encrypt(RLWE_secret_key, secret_key_square_message)

automorphism_keys = generate_automorphism_keys(RLWE_secret_key)

RLWE_prime_m = [LWE_to_RLWE(LWE_ct, automorphism_keys, RLWE_secret_key) for LWE_ct in LWE_prime_m]

RGSW = switch_RLWE_prime_to_RGSW(RLWE_prime_m, RLWE_prime_sk_square)
print(f'RGSW ct is {RGSW}')

# test if valid RGSW
message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 2
message[1] = 1
# message[2] = 2
print(f'The message is {message}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

RLWE_product_ct = multiply_RLWE_RGSW(RLWE_ct, RGSW)
print(f'RLWE_product_ct is {RLWE_product_ct}')

decrypted_message = RLWE_decrypt(RLWE_product_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}\nIt should be {message % PLAINTEXT_MODULUS} * {RGSW_message}')
assert ((decrypted_message == (message * RGSW_message) % PLAINTEXT_MODULUS).all())
# exit()


"""
Pack LWEs to a single RGSW
"""
"""print('\n-------- Packing LWEs into RLWE --------- \n')

def take_polynomial_encrypt_it_into_LWEs(polynomial):
    polynomial_coeffs = polynomial.list()
    LWE_cts = []
    for j in range(n_LATTICE_DIMENSION):
        print(f'The message is {polynomial_coeffs[j]}')
        # LWE cts
        error = get_LWE_error()
        a = np.random.randint(0, q_CIPHERTEXT_MODULUS, n_LATTICE_DIMENSION)
        ciphertext = (a, (-a.dot(LWE_secret_key) + error + polynomial_coeffs[j]) % q_CIPHERTEXT_MODULUS)
        print(f'The LWE ciphertext is {ciphertext}')
        LWE_cts.append(ciphertext)
    print(f'LWE_cts are: {LWE_cts}')
    return LWE_cts

def pack_LWEs(pre_RLWE_cts, RLWE_secret_key):
    l = log(len(pre_RLWE_cts), 2)
    if l == 0:
        print(f'Returning {pre_RLWE_cts[0]}')
        return pre_RLWE_cts[0]
    else:
        # all even indices
        ct_even = pack_LWEs([ct for i, ct in enumerate(pre_RLWE_cts) if i % 2 == 0], RLWE_secret_key)
        print(f'The even cts are {ct_even}')
        # all odd indices
        ct_odd = pack_LWEs([ct for i, ct in enumerate(pre_RLWE_cts) if i % 2 == 1], RLWE_secret_key)
        print(f'The odd cts are {ct_odd}')

        print(f'THe multiplication with X^N/2: {ct_odd[0]*x**(n_LATTICE_DIMENSION/(2**l))}')

        ct_0_summand_0 = ct_even[0] + ct_odd[0]*x**(n_LATTICE_DIMENSION/(2**l))
        ct_1_summand_0 = ct_even[1] + ct_odd[1]*x**(n_LATTICE_DIMENSION/(2**l))

        ct_0_summand_1 = ct_even[0] - ct_odd[0] * x ** (n_LATTICE_DIMENSION / (2 ** l))
        ct_1_summand_1 = ct_even[1] - ct_odd[1] * x ** (n_LATTICE_DIMENSION / (2 ** l))

        degree = 2**l +1
        automorphism_key = get_automorphism_key(degree, RLWE_secret_key)

        eval_ct_0, eval_ct_1 = evaluate_automorphism((ct_0_summand_1, ct_1_summand_1), degree, automorphism_key)

        return (ct_0_summand_0 + eval_ct_0, ct_1_summand_0 + eval_ct_1)

def LWEs_to_RLWE(LWE_cts, RLWE_secret_key):
    pre_RLWEs = [(vector_to_polynomial(a), b) for a, b in LWE_cts]
    print(f'pre_RLWEs is {pre_RLWEs}')

    packed_RLWE_ct = pack_LWEs(pre_RLWEs, RLWE_secret_key)
    print(f'packed_ct is {packed_RLWE_ct}')

    #trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, PLAINTEXT_MODULUS)
    trace_scaling_factor_inverse = inverse_mod(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)
    print(f'The inverse ({n_LATTICE_DIMENSION} in ZZ_{PLAINTEXT_MODULUS}) of the scaling factor during trace evaluation is {trace_scaling_factor_inverse}')
    normalized_packed_RLWE_ct = (packed_RLWE_ct[0] * trace_scaling_factor_inverse, packed_RLWE_ct[1] * trace_scaling_factor_inverse)

    return normalized_packed_RLWE_ct

LWE_secret_key = get_LWE_secret_key()
print(f'LWE secret key is {LWE_secret_key}')

RLWE_secret_key = tao_inverse(vector_to_polynomial(LWE_secret_key))
print(f'RLWE secret key is {RLWE_secret_key.list()}')

LWEs = take_polynomial_encrypt_it_into_LWEs(RLWE_secret_key)
print("Packing the LWEs...")

RLWE_ct = LWEs_to_RLWE(LWEs, RLWE_secret_key)

print(f'The RLWE_secret key is {RLWE_secret_key}')
print('The LWE messages were:')
for ct in LWEs:
    a = ct[0]
    b = ct[1]
    # apply secret key
    message_plus_error = (b + a.dot(LWE_secret_key)) % q_CIPHERTEXT_MODULUS
    print(f'The decrypted value is {message_plus_error}')

decrypted_message = RLWE_decrypt(RLWE_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}')


print('\n-------- Creating a RGSW ct from LWEs --------- \n')

RGSW_message = 1
print(f'RGSW ct is {RGSW_message}')
# we need 2*d RLWE_cts
# RGSW = (RLWE'(sk*m), RLWE'(m))
v_gadget_vector = RGSW_recompose_with_gadget()
print(f'Gadget vector is {v_gadget_vector}')
# create the RLWE'(m) ct

LWE_prime_m = []
for i in range(RGSW_DECOMP_LENGTH):
    encoded_message = v_gadget_vector[i] * RGSW_message
    print(f'The message to encrypt is ({v_gadget_vector[i]})*({RGSW_message})={encoded_message}')

    error = get_LWE_error()
    a = np.random.randint(0, q_CIPHERTEXT_MODULUS, n_LATTICE_DIMENSION)
    ciphertext = (a, (-a.dot(LWE_secret_key) + error + encoded_message) % q_CIPHERTEXT_MODULUS)
    #print(f'The LWE ciphertext is {ciphertext}')
    LWE_prime_m.append(ciphertext)

    print(f'LWE_prime_m_{i} ct is {ciphertext}')

automorphism_keys = generate_automorphism_keys(RLWE_secret_key)

RLWE_prime_m = [LWE_to_RLWE(LWE_ct, automorphism_keys, RLWE_secret_key) for LWE_ct in LWE_prime_m]

LWE_prime_skm = []
for i in range(RGSW_DECOMP_LENGTH):
    polynomial_message = v_gadget_vector[i] * RLWE_secret_key * RGSW_message
    print(f'The message to encrypt is ({v_gadget_vector[i]})*({RLWE_secret_key})*({RGSW_message})={polynomial_message}')

    polynomial_message_LWEs = take_polynomial_encrypt_it_into_LWEs(polynomial_message)

    LWE_prime_skm.append(polynomial_message_LWEs)

    print(f'LWE_prime_m_{i} ct is {ciphertext}')

RLWE_prime_skm = [LWEs_to_RLWE(polynomial_message_LWEs, RLWE_secret_key) for polynomial_message_LWEs in LWE_prime_skm]

# check if everything worked out
print('The RLWE_prime ct contains the following encryptions:')
for i, ct in enumerate(RLWE_prime_m):
    print(f'The message in RLWE_{i} is:')
    decrypted_message = RLWE_decrypt(ct, RLWE_secret_key)

for ct in LWE_prime_m:
    a = ct[0]
    print(f'a is {a}')
    b = ct[1]
    print(f'b is {b}')
    message_plus_error = (b + a.dot(LWE_secret_key)) % q_CIPHERTEXT_MODULUS
    print(f'The decrypted value is {message_plus_error}')


# check if everything worked out
print('The RLWE_prime ct contains the following encryptions:')
for i, ct in enumerate(RLWE_prime_skm):
    print(f'The message in RLWE_{i} is:')
    decrypted_message = RLWE_decrypt(ct, RLWE_secret_key)
    print(f'It should be: {(v_gadget_vector[i] * RLWE_secret_key * RGSW_message).list()}')

for ct in LWE_prime_skm:
    for coeff_ct in ct:
        a = coeff_ct[0]
        b = coeff_ct[1]
        message_plus_error = (b + a.dot(LWE_secret_key)) % q_CIPHERTEXT_MODULUS
        print(f'The decrypted value is {message_plus_error}')

RGSW = (RLWE_prime_skm, RLWE_prime_m)
print(f'The RGSW is {RGSW}')

message = np.zeros(n_LATTICE_DIMENSION, dtype=int)  # np.array([1,1,1,1,1,1,1,1])
message[0] = 2
message[2] = 1
print(f'The message is {message}')

RLWE_a = Rq.random_element()
print(f'RLWE public a is {RLWE_a}')

RLWE_ct = RLWE_encrypt(message, RLWE_secret_key, RLWE_a)
print(f'RLWE_ct is {RLWE_ct}')

decomposed_RLWE_ct = RGSW_decompose_polynomial_into_base(RLWE_ct[0]), RGSW_decompose_polynomial_into_base(RLWE_ct[1])
print(f'RLWE_prime_ct is {decomposed_RLWE_ct}')

sum_ct_0 = []
sum_ct_1 = []
for k in range(RGSW_DECOMP_LENGTH):
    print(type(RGSW[0][k][0]))
    print(type(RGSW[0][k][1]))
    # a * RGSW[0]
    sum_ct_0.append(decomposed_RLWE_ct[0][k] * RGSW[0][k][0])
    sum_ct_1.append(decomposed_RLWE_ct[0][k] * RGSW[0][k][1])
    # b * RGSW[1]
    print(f'RGSW_1_{k}_[0] = {RGSW[1][k][0]}')
    print(f'RLWE_prime = {decomposed_RLWE_ct[1][k]}')
    print(f'RGSW_1_{k}_[0]*RLWE_prime = {decomposed_RLWE_ct[1][k] * RGSW[1][k][0]}')
    sum_ct_0.append(decomposed_RLWE_ct[1][k] * RGSW[1][k][0])
    print(f'sum_ct[0] = {sum_ct_0}')
    sum_ct_1.append(decomposed_RLWE_ct[1][k] * RGSW[1][k][1])
print(f'sum_ct[0] = {sum_ct_0}')
print(f'sum_ct[1] = {sum_ct_1}')
RLWE_product_ct = (sum(sum_ct_0), sum(sum_ct_1))
print(f'RLWE_product_ct is {RLWE_product_ct}')

decrypted_message = RLWE_decrypt(RLWE_product_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}')
print(f'It should be {message} * {RGSW_message}')


print("This LWE to RGSW switch does not work as soon as errors are added. Why?!?!?!?")
print("Next step: Look at LWE to RGSW switch from paper :-)")
exit()
"""

"""
Test RLWE-PolynomialDB-Multiplication
"""
print('\n-------- Multiplying RLWE with polynomial DB --------- \n')

assert (
            DOCS_IN_CLUSTER == n_LATTICE_DIMENSION)  # The rows in the cluster matrix must have the same length as the ciphertext polynomials

dummy_embedding = np.random.randint(-(PLAINTEXT_MODULUS / 2), (PLAINTEXT_MODULUS / 2), size=l_EMBEDDING_DIM)
print(f'The dummy embedding is {dummy_embedding}')
# encrypt with RLWE
RLWE_secret_key = get_RLWE_secret_key()
print(f'RLWE secret key is {RLWE_secret_key}')
RLWE_cts = []
for scalar in dummy_embedding:
    RLWE_a = Rq.random_element()
    print(f'RLWE public a is {RLWE_a}')
    RLWE_ct = RLWE_encrypt(np.array([scalar]), RLWE_secret_key, RLWE_a)
    RLWE_cts.append(RLWE_ct)
print(RLWE_cts)

# test decryption
for i, ct in enumerate(RLWE_cts):
    decrypted_message = RLWE_decrypt(ct, RLWE_secret_key)
    print(f'decrypted_message is {decrypted_message}')
    assert ((decrypted_message == np.concatenate(
        (np.array([dummy_embedding[i] % PLAINTEXT_MODULUS]), np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)))).all())

# create polynomial db
db, db_polynomials = create_emb_db()
print(f'db is {db}')
print(f'db_polynomials is {db_polynomials}')

# multiply RLWEs to DBs
clusters_scoring_cts = []
for cluster in db_polynomials:
    print(f'The cluster is {cluster}')
    sum_polynomial_ct0 = []
    sum_polynomial_ct1 = []
    for i, poly_li in enumerate(db_polynomials[cluster]):
        # lift poly_li from ZZp to ZZq
        poly_li = Rq([coeff for coeff in poly_li.list()])
        print(f'The column polynomial is {poly_li}')
        ct_li = RLWE_cts[i]
        print(f'The constant term ciphertext is {ct_li}')

        # multiplication
        sum_polynomial_ct0.append(poly_li * ct_li[0])
        sum_polynomial_ct1.append(poly_li * ct_li[1])
    print(f'sum_polynomial_ct0 = {sum_polynomial_ct0}')
    print(f'sum_polynomial_ct1 = {sum_polynomial_ct1}')
    scoring_polynomial_ct = (sum(sum_polynomial_ct0), sum(sum_polynomial_ct1))
    print(f'The scoring ciphertext is {scoring_polynomial_ct}')
    clusters_scoring_cts.append(scoring_polynomial_ct)

for cluster_id, ct in enumerate(clusters_scoring_cts):
    decrypted_message = RLWE_decrypt(ct, RLWE_secret_key)
    print(f'The decrypted_message is {decrypted_message}')

    # print(f'The embedding vector is {dummy_embedding}')
    plaintext_scoring_polynomial_sum = []
    for i in range(l_EMBEDDING_DIM):
        # print(f'The db polynomial is {db_polynomials[cluster_id][i]}')
        # print(f'The LWE_plaintext_vector is {(dummy_embedding[i])}')
        # print(f'The product is {db_polynomials[cluster_id][i] * dummy_embedding[i]}')
        plaintext_scoring_polynomial_sum.append(db_polynomials[cluster_id][i] * dummy_embedding[i])
    scoring_polynomial = sum(plaintext_scoring_polynomial_sum)
    # scoring_polynomial = sum([db_polynomials[cluster_id][i] * LWE_plaintext_vector[i] for i in range(l_EMBEDDING_DIM)])
    print(f'The scoring_polynomial should be {scoring_polynomial.list()}')

    assert ((scoring_polynomial.list() == decrypted_message))

print('\n-------- Encrypt Embedding with LWE, then Convert to RLWEs with logaritmic automorphisms --------- \n')

# create keys
# create LWE key
LWE_secret_key = get_LWE_secret_key()
# calculate corresponding RLWE key
RLWE_secret_key = tao_inverse(vector_to_polynomial(LWE_secret_key))  # get_RLWE_secret_key()
# create automorphism keys
auto_keys = generate_automorphism_keys(RLWE_secret_key)

# create embedding vector
# dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=l_EMBEDDING_DIM)
dummy_embedding = np.random.randint(-(PLAINTEXT_MODULUS / 2), (PLAINTEXT_MODULUS / 2), size=l_EMBEDDING_DIM)
print(f'The dummy embedding is {dummy_embedding}')

# convert embedding to plaintext space
LWE_plaintext_vector = dummy_embedding % PLAINTEXT_MODULUS
print(f'LWE_plaintext_vector is {LWE_plaintext_vector}')
LWE_encoded_message_vector = encode_message(LWE_plaintext_vector)
print(f'The encoded LWE_message_vector is {LWE_encoded_message_vector}')

# encrypt the embedding with LWE
LWE_seed = os.urandom(LAMBDA_BYTES)
LWE_A = expand_public_key_from_seed(LWE_seed)
LWE_errors = np.array([get_LWE_error() for _ in range(l_EMBEDDING_DIM)])

LWE_cts = (LWE_seed, -LWE_A.dot(LWE_secret_key) + LWE_errors + LWE_encoded_message_vector)

# test decryption
decrypted_plaintext = LWE_decrypt(LWE_cts, LWE_secret_key)
print(f'The decrypted message is {decrypted_plaintext}')
decrypted_embedding = ((decrypted_plaintext + PLAINTEXT_MODULUS // 2) % PLAINTEXT_MODULUS) - PLAINTEXT_MODULUS // 2
print(f'The decrypted embedding is {decrypted_embedding}')
assert ((dummy_embedding == decrypted_embedding).all())

# convert LWE cts into RLWE cts
LWE_seed, LWE_bs = LWE_cts
LWE_A = expand_public_key_from_seed(LWE_seed)
print(f'LWE_ct_A is {LWE_A}')

RLWE_query_polynomials = []

for i in range(l_EMBEDDING_DIM):
    # switch vector A to polynomial
    LWE_a = LWE_A[i]
    LWE_b = LWE_bs[i]

    pre_RLWE_ct = (vector_to_polynomial(LWE_a), Rq(LWE_b))
    print(f'RLWE with wrong coefficients of degree>0 is {pre_RLWE_ct}')

    # test if switch is correct
    switched_decrypted_message = RLWE_decrypt(pre_RLWE_ct, RLWE_secret_key)
    print(f'Switched decrypted_message is {switched_decrypted_message}, it should be {LWE_plaintext_vector[i]}')
    assert (switched_decrypted_message[0] == LWE_plaintext_vector[i])

    # set all other coefficients to 0 via automorphism
    RLWE_ct = evaluate_trace(pre_RLWE_ct, auto_keys)

    decrypted_message = RLWE_decrypt(RLWE_ct, RLWE_secret_key)
    print(
        f'The decrypted message is {decrypted_message} and should be {np.concatenate([[LWE_plaintext_vector[i]], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])}')
    print(f'The LWE_plaintext_vector is {LWE_plaintext_vector}')
    assert ((decrypted_message == np.concatenate(
        [[LWE_plaintext_vector[i]], np.zeros(n_LATTICE_DIMENSION - 1, dtype=int)])).all())

    RLWE_query_polynomials.append(RLWE_ct)

print(f'The RLWE ciphertexts for the embedding query are {len(RLWE_query_polynomials)} RLWE cts of length 2x{Rq}:')
for ct in RLWE_query_polynomials:
    print(f'embedding value = {RLWE_decrypt(ct, RLWE_secret_key)}')

"""
Multiply LWE-to-RLWE converted cts to DB
"""
print('\n-------- Multiplying LWE-to-RLWE converted cts with polynomial DB --------- \n')

# create polynomial db
db, db_polynomials = create_emb_db()
print(f'db is {db}')
print(f'db_polynomials is {db_polynomials}')

# multiply RLWEs to DBs
clusters_scoring_cts = multiply_RLWEs_to_clusters(RLWE_query_polynomials, db_polynomials)

for cluster_id, ct in enumerate(clusters_scoring_cts):
    decrypted_message = RLWE_decrypt(ct, RLWE_secret_key)
    print(f'The decrypted_message is {decrypted_message}')

    plaintext_scoring_polynomial_sum = []
    for i in range(l_EMBEDDING_DIM):
        plaintext_scoring_polynomial_sum.append(db_polynomials[cluster_id][i] * dummy_embedding[i])
    scoring_polynomial = sum(plaintext_scoring_polynomial_sum)
    print(f'The scoring_polynomial should be {scoring_polynomial.list()}')

    assert ((scoring_polynomial.list() == decrypted_message))

print('\n-------- Multiplying RGSW cts to all clusters --------- \n')

# chose cluster
dummy_cluster = np.random.randint(C_NUM_CLUSTERS)
print(f'The dummy cluster is {dummy_cluster}')
u = np.zeros(C_NUM_CLUSTERS, dtype=int)
u[dummy_cluster] = 1

# encrypt unit vector to RGSW
print(f'LWE secret key is {LWE_secret_key}')
print(f'RLWE secret key is {RLWE_secret_key.list()}')

RGSWs = []
for message in u:
    RGSW_message = message
    print(f'RGSW message is {RGSW_message}')

    # encrypt message as LWE_prime
    LWE_prime_m = LWE_prime_encrypt(LWE_secret_key, RGSW_message, console_log=False)

    # encrypt sk^2
    secret_key_square_message = RLWE_secret_key * RLWE_secret_key
    RLWE_prime_sk_square = RLWE_prime_encrypt(RLWE_secret_key, secret_key_square_message, console_log=False)

    automorphism_keys = generate_automorphism_keys(RLWE_secret_key)

    RLWE_prime_m = [LWE_to_RLWE(LWE_ct, automorphism_keys, console_log=False) for LWE_ct in LWE_prime_m]

    for ct in RLWE_prime_m:
        print(f'RLWE_prime message = {RLWE_decrypt(ct, RLWE_secret_key)}')

    RGSW = switch_RLWE_prime_to_RGSW(RLWE_prime_m, RLWE_prime_sk_square, console_log=False)
    # print(f'RGSW ct is {RGSW}')
    RGSWs.append(RGSW)

result_ct0_sum = []
result_ct1_sum = []
for cluster_id, cluster_scoring_ct in enumerate(clusters_scoring_cts):
    RGSW_ct = RGSWs[cluster_id]
    prod_ct = multiply_RLWE_RGSW(cluster_scoring_ct, RGSW_ct)
    result_ct0_sum.append(prod_ct[0])
    result_ct1_sum.append(prod_ct[1])

scoring_ct = (sum(result_ct0_sum), sum(result_ct1_sum))
decrypted_message = RLWE_decrypt(scoring_ct, RLWE_secret_key)
print(f'decrypted_message is {decrypted_message}')
plaintext_scoring_polynomial = 0
for i in range(l_EMBEDDING_DIM):
    plaintext_scoring_polynomial += db_polynomials[dummy_cluster][i] * dummy_embedding[i]
print(f'The scoring_polynomial should be {plaintext_scoring_polynomial.list()}')

assert ((plaintext_scoring_polynomial.list() == decrypted_message))
