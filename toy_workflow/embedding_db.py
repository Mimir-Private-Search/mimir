"""
This file will include all Server-sided tasks to setup a clustered embedding db
"""
import numpy as np

from sage.all import *

from toy_workflow.parameters import C_NUM_CLUSTERS, SMALLEST_EMBEDDING_ELEMENT_VALUE, \
    LARGEST_EMBEDDING_ELEMENT_VALUE, DOCS_IN_CLUSTER, l_EMBEDDING_DIM, PLAINTEXT_MODULUS, s_CLUSTER_SPLITS, \
    DOCS_IN_CLUSTER_SPLIT

# define plaintext polynomial ring
R = PolynomialRing(Integers(PLAINTEXT_MODULUS), 'x')
x = R.gen()
f = x ** DOCS_IN_CLUSTER + 1
Rp = R.quotient(f, 'a')
print(f'The plaintext polynomial ring is {Rp}')


def _split_db_with_CRT_to_polynomials(db, primes):
    crt_dbs = []
    for p in primes:
        R_p = PolynomialRing(Integers(p), 'x')
        x_p = R_p.gen()
        f_p = x_p ** DOCS_IN_CLUSTER + 1
        Rp_p = R_p.quotient(f_p, 'a')

        prime_db = {}
        for cluster_id, cluster_matrix in db.items():
            transposed_matrix = cluster_matrix.transpose()
            prime_polys = []
            for row in transposed_matrix:
                prime_coeffs = [int(value) % p for value in row]
                prime_polys.append(Rp_p(prime_coeffs))
            prime_db[cluster_id] = prime_polys
        crt_dbs.append(prime_db)
    return crt_dbs


def create_emb_db(primes=None, log: bool = False):
    # Setup dummy embedding db
    # for c in clusters
    db_splits = {j: {i: [] for i in range(C_NUM_CLUSTERS)} for j in range(s_CLUSTER_SPLITS)}

    # create content as vectors
    for j in range(s_CLUSTER_SPLITS):
        for i in range(C_NUM_CLUSTERS):
            cluster_split_matrix = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1,
                                               size=(DOCS_IN_CLUSTER_SPLIT, l_EMBEDDING_DIM))
            db_splits[j][i] = (cluster_split_matrix)
    if log:
        print(
            f'There are {C_NUM_CLUSTERS} clusters with each {DOCS_IN_CLUSTER} documents embeddings of length {l_EMBEDDING_DIM}.')
        print(f'Each cluster is represented as {s_CLUSTER_SPLITS}  {db_splits[0][0].shape} matrices.')

    # each cluster has l polynomials of degree N/C -1. Each of the polynomials will be saved in a vactor.
    db_polynomials = dict()
    for j in range(s_CLUSTER_SPLITS):
        db_polynomials[j] = dict()
        for i in range(C_NUM_CLUSTERS):
            transposed_matrix = db_splits[j][i].transpose()
            polys = [Rp(list(row)) for row in transposed_matrix]
            db_polynomials[j][i] = polys
    if log:
        print(f'The plaintext polynomial ring is {Rp}')
        print(db_polynomials)

    if primes:
        db_polynomials_crt = dict()
        for j in range(s_CLUSTER_SPLITS):
            db_polynomials_crt[j] = _split_db_with_CRT_to_polynomials(db_splits[j], primes)
        if log:
            print(f'The plaintext polynomial ring is {Rp} and split into the submodules {primes}')
            print(db_polynomials_crt)
        return db_splits, db_polynomials, db_polynomials_crt
    return db_splits, db_polynomials


# returns the plaintext embedding scoring result to use it as comparison to the encrypted result
def get_brute_force_test_scoring(db_splits, cluster_id, embedding_vector):
    # Compare to simple dot-product
    # takes the desired cluster of the db, calculate the score of all embeddings in this cluster, and returns the highest score of the desired cluster
    scoring_vectors = []
    for db_split in db_splits.values():
        cluster_matrix = db_split[cluster_id]
        scoring_vectors = np.concatenate((scoring_vectors, cluster_matrix.dot(embedding_vector)))
    return scoring_vectors
