import numpy as np

from toy_workflow.crypto import expand_KS_public_key_from_seed, expand_RLWE_randomness_from_seed, LWE_to_RLWE, \
    switch_RLWE_prime_to_RGSW, multiply_RLWE_RGSW, multiply_RLWEs_to_clusters
from toy_workflow.custom_logging import log_server
from toy_workflow.parameters import q_CIPHERTEXT_MODULUS, n_LATTICE_DIMENSION, l_EMBEDDING_DIM, CRT_PRIMES, \
    s_CLUSTER_SPLITS
from toy_workflow.toy_protocol import crt_polynomial_db_split

"""
Unpack evaluation keys for a user session
"""
def unpack_eval_keys_from_seed(seed, auto_keys, RGSW_switch_key):
    seed_int = int.from_bytes(seed, "little")
    rng = np.random.default_rng(seed_int)
    expanded_auto_keys = []
    for auto_key in auto_keys:
        KSK_a = expand_KS_public_key_from_seed(None, rng=rng)
        expanded_auto_keys.append((KSK_a, auto_key))
    expanded_RGSW_switch_key = []
    for RLWE_ct in RGSW_switch_key:
        RLWE_a = expand_RLWE_randomness_from_seed(None, rng=rng)
        expanded_RGSW_switch_key.append((RLWE_a, RLWE_ct))
    return expanded_auto_keys, expanded_RGSW_switch_key

# takes the seed, and the non-random parts b of the key, and returns the expanded keys (random a, b)
def expand_eval_keys(send_keys):
    log_server.info(f"Expanding evaluation keys from seed...")
    seed_eval_keys, auto_keys, RGSW_switch_key = send_keys

    expanded_auto_keys, expanded_RGSW_switch_key = unpack_eval_keys_from_seed(seed_eval_keys, auto_keys, RGSW_switch_key)

    print(f'Evaluation keys expanded')
    # print(f'Expanded auto keys are {expanded_auto_keys}')
    # print(f'Expanded RGSW switch key is {expanded_RGSW_switch_key}')

    return expanded_auto_keys, expanded_RGSW_switch_key

"""
Process Search query
"""
def expand_RGSWs(encrypted_unit_vector, client_eval_keys, rng_query):
    log_server.info(f"Expanding RGSW cts from seed...")

    expanded_auto_keys, expanded_RGSW_switch_key = client_eval_keys

    RGSWs = []
    for LWE_prime_m in encrypted_unit_vector:
        expanded_LWE_cts = []
        for LWE_ct in LWE_prime_m:
            LWE_a = rng_query.integers(0, q_CIPHERTEXT_MODULUS, size=n_LATTICE_DIMENSION, dtype=np.int64)
            expanded_LWE_cts.append((LWE_a, LWE_ct))
        RLWE_prime_m = [LWE_to_RLWE( exp_LWE_ct, expanded_auto_keys, seed_for_auto_keys=False, console_log=False) for exp_LWE_ct in expanded_LWE_cts]

        RGSW = switch_RLWE_prime_to_RGSW(RLWE_prime_m, expanded_RGSW_switch_key, console_log=False)
        RGSWs.append(RGSW)
    print(f'RGSWs expanded')
    return RGSWs

def switch_all_LWEs_to_RLWEs(LWE_embedding_ct, expanded_auto_keys, rng_query):
    RLWE_query_polynomials = []
    LWE_A = rng_query.integers(0, q_CIPHERTEXT_MODULUS, size=(l_EMBEDDING_DIM, n_LATTICE_DIMENSION), dtype=np.int64)
    for j in range(l_EMBEDDING_DIM):
        # switch vector A to polynomial
        ct = (LWE_A[j], LWE_embedding_ct[j])
        RLWE_query_polynomials.append(LWE_to_RLWE(ct, expanded_auto_keys, seed_for_auto_keys=False, RLWE_secret_key=None, console_log=False))
    return RLWE_query_polynomials


def multiply_RLWE_scorings_with_RGSWs(RLWE_cluster_scorings, RGSWs):
    result_ct0_sum = 0
    result_ct1_sum = 0
    for cluster_scoring_ct, RGSW_ct in zip(RLWE_cluster_scorings, RGSWs):
        prod_ct = multiply_RLWE_RGSW(cluster_scoring_ct, RGSW_ct)
        result_ct0_sum += prod_ct[0]
        result_ct1_sum += prod_ct[1]
    scoring_ct = (result_ct0_sum, result_ct1_sum)
    return scoring_ct

def private_scoring_retrieval(crt_polynomial_db_splits, encrypted_embedding_vectors, expanded_client_keys, RGSWs, rng_query):

    expanded_auto_keys, _ = expanded_client_keys

    all_RLWE_db_split_scores = dict({j: [] for j in range(s_CLUSTER_SPLITS)})

    for pi, embedding_ct, crt_db_index in zip(CRT_PRIMES, encrypted_embedding_vectors, range(len(CRT_PRIMES))):

            # convert LWE to RLWE
            log_server.info(f"Switching LWEs to RLWEs for database over R_{pi}...")
            RLWE_query_polynomials = switch_all_LWEs_to_RLWEs(embedding_ct, expanded_auto_keys, rng_query)

            for j, crt_polynomial_db_split in crt_polynomial_db_splits.items():  # because rng can only be expanded once, all mod p_i calculations are done at once

                # multiply RLWE ct with all clusters of the DB
                log_server.info(f"Multiplying RLWEs to all clusters for database over R_{pi}...")
                RLWE_cluster_scorings = multiply_RLWEs_to_clusters(RLWE_query_polynomials, crt_polynomial_db_split[crt_db_index], console_log=False)

                # multiply RGSW_i with cluster_i
                # and sum all ciphertexts
                log_server.info(f"Dot-product of RGSWs and scoring RLWEs for database over R_{pi}...")
                scoring_ct = multiply_RLWE_scorings_with_RGSWs(RLWE_cluster_scorings, RGSWs)

                all_RLWE_db_split_scores[j].append(scoring_ct)
                print(f'Calculated encrypted scoring vector for database over R_{pi}')

    log_server.info(f'Calculated all scores for all {len(all_RLWE_db_split_scores)} CRT-dbs')
    print(f'The scoring_ct for all CRT-dbs are {all_RLWE_db_split_scores}')
    return all_RLWE_db_split_scores


def process_query(crt_polynomial_db_splits, sent_query, client_eval_keys):
    log_server.info(f"Processing embedding query...")

    seed_embedding_query, encrypted_unit_vector, encrypted_embedding_vectors = sent_query

    # create rng from seed
    seed_int = int.from_bytes(seed_embedding_query, "little")
    rng_query = np.random.default_rng(seed_int)

    RGSWs = expand_RGSWs(encrypted_unit_vector, client_eval_keys, rng_query)

    RLWE_db_scores = private_scoring_retrieval(crt_polynomial_db_splits, encrypted_embedding_vectors, client_eval_keys, RGSWs, rng_query)

    return RLWE_db_scores