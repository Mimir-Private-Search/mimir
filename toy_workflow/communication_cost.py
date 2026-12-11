from math import ceil, log
from toy_workflow.parameters import LAMBDA_BYTES, q_CIPHERTEXT_MODULUS, l_EMBEDDING_DIM, n_LATTICE_DIMENSION, \
    KS_DECOMP_LENGTH, RGSW_DECOMP_LENGTH, CRT_PRIMES, C_NUM_CLUSTERS, s_CLUSTER_SPLITS, PCA_DIMENSION, \
    EMBEDDING_DIMENSION, EMBEDDING_MODEL_SIZE, NUM_FINE_CLUSTERS

LOG_Q = ceil(log(q_CIPHERTEXT_MODULUS, 2))


def get_model_cost():
    return EMBEDDING_MODEL_SIZE


def get_pca_matrix_cost():
    # reduction matrix
    matrix_elements = EMBEDDING_DIMENSION * PCA_DIMENSION
    # mean vector
    mean = EMBEDDING_DIMENSION

    storage_size = (matrix_elements + mean) * 32  # each value is stored as float32
    return storage_size


def get_centroids_cost():
    # number of centroids
    centroids = NUM_FINE_CLUSTERS
    # dimension of space
    dimension = EMBEDDING_DIMENSION

    storage_size = centroids * dimension * 32 # each value is stored in float32
    return storage_size

def get_one_time_eval_keys_cost():
    # seed_size for both keys
    seed_size = LAMBDA_BYTES*8

    # trace_eval_key (= log(n) KSKs)
    size_of_one_ring_polynomial = n_LATTICE_DIMENSION * LOG_Q
    KSK_size_without_a = KS_DECOMP_LENGTH * size_of_one_ring_polynomial
    trace_eval_key_size = int(log(n_LATTICE_DIMENSION, 2)) * KSK_size_without_a

    # RGSW Switching Key (= RLWE_prime ct = d_RGSW * RLWE cts)
    RGSW_switch_key_size = RGSW_DECOMP_LENGTH * size_of_one_ring_polynomial

    return (seed_size, trace_eval_key_size, RGSW_switch_key_size)


def get_query_cost():
    # seed size for both encryptions
    seed_size = LAMBDA_BYTES*8

    # decompose embedding vector into CRT classes:
    crt_scaling = len(CRT_PRIMES)

    # LWE encryption of embedding vector
    embedding_size = crt_scaling * l_EMBEDDING_DIM * 1 *  LOG_Q

    # RGSW
    unit_vector_size = C_NUM_CLUSTERS * RGSW_DECOMP_LENGTH * LOG_Q

    return (seed_size, embedding_size, unit_vector_size)

def get_response_cost():
    # for each CRT class we have a response
    crt_scaling = len(CRT_PRIMES)

    # RLWE ct without seed
    size_of_one_ring_polynomial = n_LATTICE_DIMENSION * LOG_Q
    rlwe_ct_size = 2 * size_of_one_ring_polynomial

    # each cluster is split into partitions of size n_LATTICE_DIMENSION
    db_splits = s_CLUSTER_SPLITS

    # response size
    response_size = db_splits * crt_scaling * rlwe_ct_size

    return response_size