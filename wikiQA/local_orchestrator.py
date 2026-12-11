"""
local_orchestrator.py

This file runs all steps needed to process the dataset into embeddings used in Mimir.
To save time, if evaluations are rerun on the same dataset, comment out prepare_dataset(), helper_func() and stack_shard_embeddings()
"""

import time

# from wikiQA import convert_clustered_database_for_cpp
from wikiQA.parameters import NUM_SHARDS, DATASET_NUM_DOCS, DEVICE, EMBEDDING_MODEL, NORMALIZED_EMBEDDINGS, \
    CLUSTER_WITH_SPLITTING, CLUSTER_WITH_SUBCLUSTERS_AND_SPLITTING, CLUSTER_WITH_SUBCLUSTERS
if CLUSTER_WITH_SUBCLUSTERS:
    from wikiQA.cluster_with_subclusters import cluster_embeddings_kmeans
elif CLUSTER_WITH_SUBCLUSTERS_AND_SPLITTING:
    from wikiQA.cluster_with_subclusters_and_splitting import cluster_embeddings_kmeans
elif CLUSTER_WITH_SPLITTING:
    from wikiQA.cluster_with_splitting import cluster_embeddings_kmeans

from wikiQA.create_embeddings import create_embeddings_for_shard
from wikiQA.pca_and_quantization import pca_reduce_embeddings, reduce_clustered_embeddings
from wikiQA.prepare_dataset import prepare_dataset
from wikiQA.stack_shard_embeddings import stack_shard_embeddings

start_total = time.time()

# split dataset into shards
#prepare_dataset()

# on each machine, create embeddings
def helper_func():  # this is needed somehow, such that Transformers is not globally imported on a level with faiss. At least I explained it this way to myself.
    from sentence_transformers import SentenceTransformer
    transformer_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=None
    )
    transformer_model.max_seq_length = 512
    for shard_index in range(NUM_SHARDS):
        create_embeddings_for_shard(shard_index, model=transformer_model, device=DEVICE)
#helper_func()
print(f"### The embedding generation finished at {time.strftime('%H:%M:%S')}")

# put all embeddings together
#stack_shard_embeddings()
print(f"### The merging of the shards finished at {time.strftime('%H:%M:%S')}")

# reduce embeddings via PCA and quantization/embedding precision reduction
pca_reduce_embeddings(cosine_similarity=NORMALIZED_EMBEDDINGS)
print(f"### The pca reduction and quantization finished at {time.strftime('%H:%M:%S')}")

# cluster with kmeans
cluster_embeddings_kmeans(cosine_similarity=NORMALIZED_EMBEDDINGS)
print(f"### The clustering finished at {time.strftime('%H:%M:%S')}")

# reduce clustered embeddings
reduce_clustered_embeddings(cosine_similarity=NORMALIZED_EMBEDDINGS)

print(f"### For {DATASET_NUM_DOCS} documents it takes {time.strftime('%H:%M:%S', time.gmtime((time.time() - start_total)))} ")
