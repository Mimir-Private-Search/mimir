"""
This file contains all functions that are used from client side, to do a query.
"""
import os
from math import prod

import numpy as np

from toy_workflow.crypto import get_LWE_secret_key, tao_inverse, vector_to_polynomial, generate_automorphism_keys, \
    RLWE_prime_encrypt, LWE_prime_encrypt, LWE_encrypt, RLWE_decrypt
from toy_workflow.custom_logging import log_client_crypto, log_client
from toy_workflow.parameters import CRT_PRIMES, LAMBDA_BYTES, C_NUM_CLUSTERS, n_LATTICE_DIMENSION, NUM_SEARCH_RESULTS


"""
Key Generation
"""
def generate_secret_keys():
    log_client_crypto.info("Secret keys")
    # create LWE key
    LWE_secret_key = get_LWE_secret_key()
    print(f'LWE secret key sampled')
    # calculate corresponding RLWE key
    RLWE_secret_key = tao_inverse(vector_to_polynomial(LWE_secret_key, console_log=False))
    print(f'RLWE secret calculated')

    return LWE_secret_key, RLWE_secret_key


def get_evaluation_keys_with_seed(RLWE_secret_key, seed):
    seed_int = int.from_bytes(seed, "little")
    rng = np.random.default_rng(seed_int)

    auto_keys = generate_automorphism_keys(RLWE_secret_key, rng_from_seed=rng, console_log=False)
    RGSW_switch_key = RLWE_prime_encrypt(RLWE_secret_key, RLWE_secret_key * RLWE_secret_key, rng_from_seed=rng,
                                         console_log=False)
    return auto_keys, RGSW_switch_key


def generate_eval_keys(RLWE_secret_key):
    # sample seed for all evaluation keys
    seed_eval_keys = os.urandom(LAMBDA_BYTES)

    log_client_crypto.info("Evaluation keys")
    # create automorphism keys
    auto_keys, RGSW_switch_key = get_evaluation_keys_with_seed(RLWE_secret_key, seed_eval_keys)
    print(f'Evaluation keys generated')
    # print(f'Auto keys are {auto_keys}')
    # print(f'RGSW switch key is {RGSW_switch_key}')

    return (seed_eval_keys, auto_keys, RGSW_switch_key)


"""
CRT Helper Functions
"""
# split embedding vector into CRT Restklassen
def split_embedding_vector_into_crt_classes(embedding_vector):
    return [embedding_vector % p for p in CRT_PRIMES]


# combines the results of each CRT db into one over ZZ_(prod(p_i))
def crt_combine(residues, primes) -> int:
    modulus = 1
    for p in primes:
        modulus *= p
    total = 0
    for r, p in zip(residues, primes):
        partial = modulus // p
        inv = pow(partial, -1, p)
        total += r * partial * inv
    return total % modulus


"""
Private Query Generation
"""
def encrypt_cluster_index(query_cluster, LWE_secret_key, rng_query):
    log_client.info("Encrypting the cluster index...")
    # encrypt LWE_prime ct for unit vector
    unit_vector = np.zeros(C_NUM_CLUSTERS, dtype=int)
    unit_vector[query_cluster] = 1
    encrypted_unit_vector = []
    for message in unit_vector:
        RGSW_message = message
        # encrypt message as LWE_prime
        LWE_prime_m = LWE_prime_encrypt(LWE_secret_key, RGSW_message, rng=rng_query, console_log=False)
        encrypted_unit_vector.append(LWE_prime_m)
    return encrypted_unit_vector


def encrypt_embedding_vectors(embedding_vectors, LWE_secret_key, rng_query):
    log_client.info("Encrypting all embedding vectors with respective plaintext modules p_i...")
    # encrypt LWE for embedding vectors
    encrypted_embedding_vectors = []
    for ev, pi in zip(embedding_vectors, CRT_PRIMES):
        encrypted_embedding_vectors.append(
            LWE_encrypt(ev, LWE_secret_key, None, plaintext_module=pi, rng=rng_query, console_log=False))
    return encrypted_embedding_vectors


def generate_private_query(LWE_secret_key, query_cluster, embedding_vector):

    # ciphertext seed
    # seed for embedding and unit vector
    seed_embedding_query = os.urandom(LAMBDA_BYTES)
    seed_int = int.from_bytes(seed_embedding_query, "little")
    rng_query = np.random.default_rng(seed_int)

    encrypted_unit_vector = encrypt_cluster_index(query_cluster, LWE_secret_key, rng_query)

    log_client.info("Splitting the embedding vector in CRT fields ...")
    embedding_vectors = split_embedding_vector_into_crt_classes(embedding_vector)
    print(f'The CRT embedding vectors are {embedding_vectors}')

    encrypted_embedding_vectors = encrypt_embedding_vectors(embedding_vectors, LWE_secret_key, rng_query)

    print(f'Query ciphertexts generated')
    # print(f'Unit vector ct is {encrypted_unit_vector}')
    # print(f'Embedding vector cts are {encrypted_embedding_vectors}')

    return (seed_embedding_query, encrypted_unit_vector, encrypted_embedding_vectors)


"""
Decrypt and Process response
"""
def decrypt_all_scoring_cts(RLWE_db_scores, RLWE_secret_key):
    log_client.info("Decrypting all scoring cts...")
    decrypted_scoring_vectors = []
    for ct, pi in zip(RLWE_db_scores, CRT_PRIMES):
        decrypted_scoring_vector = RLWE_decrypt(ct, RLWE_secret_key, plaintext_modulus=pi, console_log=False)
        decrypted_scoring_vectors.append(decrypted_scoring_vector)
    return decrypted_scoring_vectors


def reconstruct_scorings(decrypted_scoring_vectors):
    log_client.info("Reconstructing the scoring values with CRT")
    scorings = []
    for coeff_index in range(n_LATTICE_DIMENSION):
        residues_i = [int(scoring_vec[coeff_index]) for scoring_vec in decrypted_scoring_vectors]
        # print(f'The residues for coeff_index {coeff_index} are {residues_i}')
        # print(f'They are isomorphic to {crt_combine(residues_i, CRT_PRIMES)} mod {prod(CRT_PRIMES)}')
        scorings.append(crt_combine(residues_i, CRT_PRIMES))

    print(f'The scorings in ZZp are {scorings}')
    # convert into ZZ
    modulus_p = prod(CRT_PRIMES)
    normalized_scorings = ((np.array(scorings,
                                     dtype=int) + modulus_p // 2) % modulus_p) - modulus_p // 2  # lift to original space
    log_client.info(f'The scorings are {normalized_scorings}')
    return normalized_scorings


def get_top_results(all_scorings):
    highest_values = np.argpartition(all_scorings, -NUM_SEARCH_RESULTS)[-NUM_SEARCH_RESULTS:]
    indices_of_highest_values = highest_values[np.argsort(all_scorings[highest_values])]
    return indices_of_highest_values


def process_response(response, RLWE_secret_key):
    all_RLWE_db_scores = response

    all_scorings = []
    for RLWE_db_scores in all_RLWE_db_scores.values():
        # for each split of a cluster
        decrypted_scoring_vectors = decrypt_all_scoring_cts(RLWE_db_scores, RLWE_secret_key)
        normalized_scorings = reconstruct_scorings(decrypted_scoring_vectors)
        all_scorings = np.concatenate((all_scorings, normalized_scorings))

    # output search result indices
    search_result_indices = get_top_results(all_scorings)
    print(f'The scoring vector is {all_scorings}')
    log_client.info(f'The search results are at indices {search_result_indices}')

    return all_scorings, search_result_indices
