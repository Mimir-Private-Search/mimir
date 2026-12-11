"""
This file calculates the distribution of the resulting scorings during query-database-multiplication - WITHOUT CRT decomposition.
To verify the distribution we run simulations fo dummy plaintext queries and compare to the theoretical distribution.
The distribution is used, to decide on how large scalars must be encrypted with our encryption scheme, thus lets us
decide on a PLAINTEXT_MODULO, with the possibility of an overflow being negiligible.
"""
import numpy as np

from sage.all import *

from toy_workflow.embedding_db import create_emb_db
from toy_workflow.parameters import SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE, l_EMBEDDING_DIM, \
    C_NUM_CLUSTERS, NUM_SEARCH_RESULTS, DOCS_IN_CLUSTER, PLAINTEXT_MODULUS
from toy_workflow.probability_distributions import plaintext_distribution, verify_plaintext_distribution
from toy_workflow.search import get_top_results

# define plaintext polynomial ring
R = PolynomialRing(Integers(PLAINTEXT_MODULUS), 'x')
x = R.gen()
f = x**DOCS_IN_CLUSTER + 1
Rp = R.quotient(f, 'a')
print(f'The plaintext polynomial ring is {Rp}')

#### Distribution of the plaintext scores (= polynomial coefficients of each cluster)
print('\n-------- Simulation of Scoring Values --------- \n')

num_tests = 10000
coefficients = []

for i in range(num_tests):
    print(i)
    db, db_polynomials = create_emb_db()

    ### query
    dummy_embedding = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=l_EMBEDDING_DIM)
    dummy_cluster = np.random.randint(C_NUM_CLUSTERS)

    ### dot-product-query
    cluster_matrix = db[dummy_cluster]
    scoring_vector = cluster_matrix.dot(dummy_embedding)
    search_result_indices = get_top_results(scoring_vector)

    ### polynomial query (simulates our protocol steps, but unencrypted)
    # define unit vector for cluster
    u = np.zeros(C_NUM_CLUSTERS, dtype=int)
    u[dummy_cluster] = 1
    # convert embeddig values into constant polynomials
    query_polynomials = [Rp(e) for e in dummy_embedding]

    # mulitply to each cluster in db
    scoring_polynomials = dict()
    for c in range(C_NUM_CLUSTERS):
        scoring_polynomial = sum([db_polynomials[c][i] * query_polynomials[i] for i in range(l_EMBEDDING_DIM)])
        coefficients += scoring_polynomial.list()
        scoring_polynomials[c] = scoring_polynomial

    # chose the result of the desired cluster
    result_polynomial = sum([u[i] * scoring_polynomials[i] for i in range(C_NUM_CLUSTERS)])

    # convert polynomial to result vector and compare
    scoring_vector_in_ZZp = np.array(result_polynomial.list(), dtype=int)
    mimir_scoring_vector = ((scoring_vector_in_ZZp + PLAINTEXT_MODULUS // 2) % PLAINTEXT_MODULUS) - PLAINTEXT_MODULUS // 2  # lift to original space
    mimir_search_result_indices = get_top_results(scoring_vector)

    if (scoring_vector != mimir_scoring_vector).any():
        print(f'The brute-force scoring vector is {scoring_vector}')
        print(f'The brute-force highest {NUM_SEARCH_RESULTS} scores are {scoring_vector[search_result_indices]} at indices {search_result_indices}')
        print(f'The scoring vector is {mimir_scoring_vector}')
        print(f'The highest {NUM_SEARCH_RESULTS} scores are {mimir_scoring_vector[mimir_search_result_indices]} at indices {mimir_search_result_indices}')

    assert ((scoring_vector == mimir_scoring_vector).all())


print('\n-------- Compare Simulation Results with Theoreticl Distribution --------- \n')
# centered lift of coefficients, to center around 0
coefficients = np.array(coefficients, dtype=int)
coefficients = ((coefficients + PLAINTEXT_MODULUS // 2) % PLAINTEXT_MODULUS) - PLAINTEXT_MODULUS // 2
Xi_scores, PMF_scores = plaintext_distribution()
verify_plaintext_distribution(coefficients, PMF_scores, Xi_scores)