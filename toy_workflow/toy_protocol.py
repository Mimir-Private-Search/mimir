from math import ceil
import numpy as np
from sage.all import *

from toy_workflow.protocol_client import split_embedding_vector_into_crt_classes, crt_combine, get_top_results
from toy_workflow.embedding_db import create_emb_db
from toy_workflow.parameters import *

# define plaintext polynomial ring
R = PolynomialRing(Integers(PLAINTEXT_MODULUS), 'x')
x = R.gen()
f = x**DOCS_IN_CLUSTER + 1
Rp = R.quotient(f, 'a')
print(f'The plaintext polynomial ring is {Rp}')


print('\n-------- Creating Embedding Database --------- \n')

# Setup DUMMY embedding db  TODO create real embedding database
db_splits, db_splits_polynomials, crt_polynomial_db_splits = create_emb_db(primes=CRT_PRIMES)


print('\n-------- Testing a Query --------- \n')

#### The dummy query
dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=l_EMBEDDING_DIM)
print(f'The dummy embedding is {dummy_embedding}')
dummy_cluster = np.random.randint(C_NUM_CLUSTERS)
print(f'The dummy cluster is {dummy_cluster}')

# Compare to simple dot-product
print("##### Dot-Product-Search #####")
# takes the desired cluster of the db, calculate the score of all embeddings in this cluster, and returns the highest score of the desired cluster
scoring_vectors = []
for db_split in db_splits.values():
    cluster_matrix = db_split[dummy_cluster]
    scoring_vectors = np.concatenate((scoring_vectors, cluster_matrix.dot(dummy_embedding)))
search_result_indices = get_top_results(scoring_vectors)
print(f'The scoring vector is {scoring_vectors}')
print(f'The highest {NUM_SEARCH_RESULTS} scores are {scoring_vectors[search_result_indices]} at indices {search_result_indices}')
assert (len(scoring_vectors) == DOCS_IN_CLUSTER)


"""
# This is commented, because the PLAINTEXT_MODULUS would need to be set much much higher, than with the CRT version. 
# But conceptually it works :-)

#### BUT this is not adapted to the clusters being split into s_CLUSTER_SPLITS and then run. Changes should be straightforward to the brute-force search

print("##### Plaintext Polynomial Search #####")

# create embedding vector
# done already as dummy_embedding

# create cluster index vector
u = np.zeros(C_NUM_CLUSTERS, dtype=int)
u[dummy_cluster] = 1

# convert embedding vector to a polynomial vector
query_polynomials = [Rp(e) for e in dummy_embedding]
print(f'The query polynomials are {query_polynomials}')

scoring_polynomials = dict()
for c in range(C_NUM_CLUSTERS):
    # multiply embedding vector to all db_polynomials
    # add all l polynomials
    scoring_polynomial = sum([db_polynomials[c][i] * query_polynomials[i] for i in range(l_EMBEDDING_DIM)])
    scoring_polynomials[c] = scoring_polynomial
# Intermediate state: For each cluster we have one polynomial of degree N/C with the coefficients being the scores

# for each element in unit vector, multiply to score polynomial and sum. Only desired cluster will remain.
result_polynomial = sum([u[i] * scoring_polynomials[i] for i in range(C_NUM_CLUSTERS)])

# convert polynomial to result vector and compare
scoring_vector_in_ZZp = np.array(result_polynomial.list(), dtype=int)
mimir_scoring_vector = ((scoring_vector_in_ZZp + PLAINTEXT_MODULUS // 2) % PLAINTEXT_MODULUS) - PLAINTEXT_MODULUS // 2  # lift to original space
mimir_search_result_indices = get_top_results(mimir_scoring_vector)
print(f'The scoring vector is {mimir_scoring_vector}')
print(f'The highest {NUM_SEARCH_RESULTS} scores are {mimir_scoring_vector[mimir_search_result_indices]} at indices {mimir_search_result_indices}')

assert(search_result_indices == mimir_search_result_indices)

"""

print('\n-------- Creating Embedding Database with CRT Decompositiion --------- \n')

# Setup DUMMY embedding db
print('db=', db_splits)
print(crt_polynomial_db_splits)

print('\n-------- Testing a Query with CRT Decomposition --------- \n')
# create embedding vector
# done already as dummy_embedding
print(f'The dummy embedding is {dummy_embedding}')

embedding_queries = split_embedding_vector_into_crt_classes(dummy_embedding)
print(f'The embedding queries are {embedding_queries}, and together are isomorphic to {dummy_embedding}')

# create cluster index vector
u = np.zeros(C_NUM_CLUSTERS, dtype=int)
u[dummy_cluster] = 1

print(f'The query are LWE: {embedding_queries}, RGSW: {u}')

#for each CRT db do:
all_crt_scoring_polynomials = []
for crt_polynomial_db_split in crt_polynomial_db_splits.values():
    crt_scoring_polynomials = []
    for i, crt_db in enumerate(crt_polynomial_db_split):

        print(f"The CRT db is {crt_db}")

        # define ring of prime modulo
        p = CRT_PRIMES[i]
        R_p = PolynomialRing(Integers(p), 'x')
        x_p = R_p.gen()
        f_p = x_p ** DOCS_IN_CLUSTER + 1
        Rp_p = R_p.quotient(f_p, 'a')

        # convert query vectors to a polynomial vectors
        query_vector_p = embedding_queries[i]
        query_polynomials = [Rp_p(e) for e in query_vector_p]
        print(f'The query polynomials are {query_polynomials}')

        scoring_polynomials = dict()
        for c in range(C_NUM_CLUSTERS):
            # multiply embedding vector to all db_polynomials
            # add all l polynomials
            scoring_polynomial = sum([crt_db[c][i] * query_polynomials[i] for i in range(l_EMBEDDING_DIM)])
            print(f'The scoring polynomial for cluster {c} is {scoring_polynomial}')
            scoring_polynomials[c] = scoring_polynomial
        # Intermediate state: For each cluster we have one polynomial of degree N/C with the coefficients being the scores
        print(f'The scoring polynomials are {scoring_polynomials}')

        # for each element in the unit vector, multiply to score polynomial and sum. Only desired cluster will remain.
        result_polynomial = sum([u[i] * scoring_polynomials[i] for i in range(C_NUM_CLUSTERS)])
        print(f'The result polynomial of the desired cluster {dummy_cluster} is {result_polynomial}')
        crt_scoring_polynomials.append(result_polynomial)

    print(f'The scorings for each CRT class are {crt_scoring_polynomials}')
    all_crt_scoring_polynomials.append(crt_scoring_polynomials)

# put all crt results together
cluster_scorings = []
for cluster_split in all_crt_scoring_polynomials:
    scorings = []
    for coeff_index in range(DOCS_IN_CLUSTER_SPLIT):
        residues_i = [int(poly.list()[coeff_index]) for poly in cluster_split]
        print(f'The residues for coeff_index {coeff_index} are {residues_i}')
        print(f'They are isomorphic to {crt_combine(residues_i, CRT_PRIMES)} mod {prod(CRT_PRIMES)}')
        scorings.append(crt_combine(residues_i, CRT_PRIMES))
    cluster_scorings = np.concatenate((cluster_scorings, scorings))


print(f'The scorings in ZZp are {cluster_scorings}')

# convert polynomial to result vector and compare
mimir_scoring_vector = ((np.array(cluster_scorings, dtype=int) + prod(CRT_PRIMES) // 2) % prod(CRT_PRIMES)) - prod(CRT_PRIMES) // 2  # lift to original space
mimir_search_result_indices = get_top_results(mimir_scoring_vector)
print(f'The scoring vector is {mimir_scoring_vector}')
print(f'The highest {NUM_SEARCH_RESULTS} scores are {mimir_scoring_vector[mimir_search_result_indices]} at indices {mimir_search_result_indices}')

assert(search_result_indices == mimir_search_result_indices)
assert((scoring_vectors == mimir_scoring_vector).all())
