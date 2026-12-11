from math import prod

import numpy as np

from toy_workflow.protocol_client import generate_secret_keys, generate_eval_keys, generate_private_query, \
    process_response
from toy_workflow.communication_cost import get_one_time_eval_keys_cost, get_query_cost, get_response_cost, \
    get_pca_matrix_cost, get_model_cost
from toy_workflow.custom_logging import log_client, log_client_cost, log_server, log_server_cost, log_client_crypto
from toy_workflow.embedding_db import create_emb_db, get_brute_force_test_scoring
from toy_workflow.parameters import CRT_PRIMES, N_NUM_DOCS, DOCS_IN_CLUSTER, l_EMBEDDING_DIM, C_NUM_CLUSTERS, \
    SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE
from toy_workflow.protocol_server import expand_eval_keys, process_query


############ SERVER #############
# setup server
log_server.info(f"Creating CRT-seperated embedding databases: \nThere are {N_NUM_DOCS} documents split into "
    f"{C_NUM_CLUSTERS} clusters with each containing {DOCS_IN_CLUSTER} elements of embedding length {l_EMBEDDING_DIM}. "
    f"The elements are encoded in F_{prod(CRT_PRIMES)}.\n"
    f"The DB is split into {len(CRT_PRIMES)} databases over F_pi, with pi€{CRT_PRIMES}. ")

test_db, _, crt_polynomial_dbs = create_emb_db(primes=CRT_PRIMES) # TODO create real db


############ CLIENT #############

# setup client - crypto
log_client_crypto.info("One-time - Key Generation ...")
LWE_secret_key, RLWE_secret_key = generate_secret_keys()
evaluation_keys = generate_eval_keys(RLWE_secret_key)

# client sending
send_keys = evaluation_keys
seed_size, trace_eval_key_size, RGSW_switch_size = get_one_time_eval_keys_cost()
one_time_cost = sum([seed_size, trace_eval_key_size, RGSW_switch_size])
log_client_cost.info(f"Sending Evaluation keys: seed + auto_keys + RGSW_switch_key = {seed_size} + {trace_eval_key_size} + {RGSW_switch_size} = {one_time_cost} bit = {one_time_cost/8} Bytes")

# setup client - search
model_cost = get_model_cost()
pca_cost = get_pca_matrix_cost()
# TODO centroids_cost = get_centroids_size()
log_client_cost.info(f"Downloading 1) embedding model + 2) PCA matrix and mean + 3) cluster centroids = {model_cost} + {pca_cost} + {"todo"} = {model_cost+pca_cost} bit = {(model_cost+pca_cost)/8} Bytes") # TODO

# client processing
log_client.info("Input search query:")
# TODO text_query = input("I am searching for: ")
text_query = "Emma"

log_client.info("Creating embedding vector and assigning a cluster...")
#query_cluster, embedding = get_cluster_and_encoded_embedding_vector(text_query) TODO
query_cluster = np.random.randint(C_NUM_CLUSTERS)
print(f'The dummy cluster is {query_cluster}')

embedding_vector = np.random.randint(SMALLEST_EMBEDDING_ELEMENT_VALUE, LARGEST_EMBEDDING_ELEMENT_VALUE + 1, size=l_EMBEDDING_DIM)
print(f'The embedding vector is {embedding_vector}')

# create query parts
query = generate_private_query(LWE_secret_key, query_cluster, embedding_vector)

# client sending
send_query = query
seed_size, ct_embedding_size, ct_unit_vector_size = get_query_cost()
query_cost = sum([seed_size, ct_embedding_size, ct_unit_vector_size])
log_client_cost.info(f"Sending embedding query: seed + embeddings_ct + unit_vector_ct = {seed_size} + {ct_embedding_size} + {ct_unit_vector_size} = {query_cost} bit = {query_cost/8} Bytes")


######### SERVER ##########

# server one-time per user-session
log_client_crypto.info("One-time - Expand evaluation keys ...")
client_eval_keys = expand_eval_keys(send_keys)

# process a single query
RLWE_db_scores = process_query(crt_polynomial_dbs, send_query, client_eval_keys)

# return all #CRT ciphertexts for each CRT db
# server sending
sent_response = RLWE_db_scores
response_size = get_response_cost()
log_server_cost.info(f"Sending result scoring ct for all CRT dbs of each cluster split back to client: {response_size} bit = {response_size/8} Bytes")

############ CLIENT #############
# client processing
scorings, _ = process_response(sent_response, RLWE_secret_key)

test_scorings = get_brute_force_test_scoring(db_splits=test_db, cluster_id=query_cluster, embedding_vector=embedding_vector)
assert((scorings == test_scorings).all())

