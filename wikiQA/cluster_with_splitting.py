
"""
clusters.py
Clusters are decided via kmeans, and spkit further until all clusters have exactly NUM_DOCS/NUM_CLUSTERS many elements.
"""

import os
from collections import deque

import numpy as np
import faiss

from wikiQA.parameters import EMBEDDING_OUTPUT_DIR, KMEANS_N_ITER, KMEANS_N_REDO, \
    NUM_CLUSTERS, CLUSTERS_OUTPUT_DIR, DOUBLE_ASSIGNMENT_PERCENT, DATASET_NUM_DOCS, NUM_FINE_CLUSTERS, \
    EMBEDDING_DIMENSION, MRL_TRUNCATION, NORMALIZED_EMBEDDINGS

NUM_SUPER_CLUSTERS = NUM_CLUSTERS


def balanced_kmeans(embeddings, num_clusters, n_iters=10, kmeans_niter=20,
                     kmeans_nredo=3, seed=42, gpu=True):
    """
    Capacity-constrained k-means. Produces clusters whose sizes differ by
    at most 1 (exact equal size when N is divisible by num_clusters).
    """
    N, dim = embeddings.shape[0], embeddings.shape[1]

    # 1. Get a good starting point via standard (unconstrained) k-means
    km = faiss.Kmeans(dim, num_clusters, niter=kmeans_niter, nredo=kmeans_nredo,
                       verbose=True, gpu=gpu, seed=seed)
    km.train(embeddings)
    centroids = km.centroids.copy()

    # exact target sizes; remainder distributed one-per-cluster
    base_size, remainder = divmod(N, num_clusters)
    target_sizes = np.array(
        [base_size + 1 if i < remainder else base_size for i in range(num_clusters)]
    )
    assert target_sizes.sum() == N

    assignment = np.full(N, -1, dtype=int)

    for iteration in range(n_iters):
        # distance of every point to every centroid, sorted nearest -> farthest
        index = faiss.IndexFlatL2(dim)
        index.add(np.ascontiguousarray(centroids.astype("float32")))
        dists, order = index.search(np.ascontiguousarray(embeddings[:]), num_clusters)

        capacity = target_sizes.copy()
        new_assignment = np.full(N, -1, dtype=int)

        # margin: bigger = more "constrained" / confident about its top choice
        margin = dists[:, 1] - dists[:, 0] if num_clusters > 1 else np.zeros(N)
        priority_order = np.argsort(-margin)

        for doc_id in priority_order:
            for choice_rank in range(num_clusters):
                cluster_id = order[doc_id, choice_rank]
                if capacity[cluster_id] > 0:
                    new_assignment[doc_id] = cluster_id
                    capacity[cluster_id] -= 1
                    break
            # capacity always has room somewhere since sum(target_sizes) == N

        print(f"Iteration {iteration + 1}: "
              f"{np.sum(new_assignment != assignment)} reassignments")

        if np.array_equal(new_assignment, assignment):
            print(f"Converged after {iteration + 1} iterations.")
            assignment = new_assignment
            break
        assignment = new_assignment

        # M-step: recompute centroids from the real (capacity-respecting) assignment
        for c in range(num_clusters):
            members = embeddings[assignment == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)

    cluster_assignments = [np.where(assignment == c)[0].tolist() for c in range(num_clusters)]
    return cluster_assignments, centroids

def cluster_embeddings_kmeans(cosine_similarity=True):

    # create output directory
    os.makedirs(CLUSTERS_OUTPUT_DIR, exist_ok=True)

    print("Loading memmap...")
    if not cosine_similarity:
        embeddings = np.memmap(
            EMBEDDING_OUTPUT_DIR + f"/all_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
        )
    else:
        embeddings = np.memmap(
            EMBEDDING_OUTPUT_DIR + f"/all_normalized_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
        )

    NUM_SUPER_CLUSTERS = NUM_CLUSTERS
    cluster_assignments, super_centroids = balanced_kmeans(
        embeddings, NUM_SUPER_CLUSTERS, gpu=True, seed=42
    )

    np.save(CLUSTERS_OUTPUT_DIR + f"/centroids{'_normalized' if cosine_similarity else ''}.npy",
            super_centroids)

    np.save(
        f"{CLUSTERS_OUTPUT_DIR}/fine_to_supercluster_mapping{"_normalized" if cosine_similarity else ""}.npy",
        [i for i in range(NUM_SUPER_CLUSTERS)]
    )

    sentence_ids = np.load(EMBEDDING_OUTPUT_DIR + "/all_sentence_ids_stacked.npy", allow_pickle=True)

    print("Padding clusters to equal size...")
    max_cluster_size = max(len(indices) for indices in cluster_assignments)
    print(f"Max cluster size (padding target): {max_cluster_size}")

    final_shapes = []

    print("Final supercluster sizes:")
    difference = 0
    for cluster_id, indices in enumerate(cluster_assignments):
        difference += abs(len(indices) - DATASET_NUM_DOCS*(1+ DOUBLE_ASSIGNMENT_PERCENT/100)/NUM_CLUSTERS)

        real_size = len(indices)
        print(f"Cluster {cluster_id}: {real_size} real documents")

        # Create fixed-size memmap
        cluster_memmap_path = f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_id}_embeddings{"_normalized" if cosine_similarity else ""}.dat"

        cluster_memmap = np.memmap(
            cluster_memmap_path,
            dtype="float32",
            mode="w+",
            shape=(max_cluster_size, EMBEDDING_DIMENSION)
        )

        # Fill with zeros first
        cluster_memmap[:] = 0.0

        # Copy real embeddings
        if real_size > 0:
            cluster_memmap[:real_size] = embeddings[indices]

        cluster_memmap.flush()

        if MRL_TRUNCATION and NORMALIZED_EMBEDDINGS:
            mrl_unnormalized_embeddings = np.memmap(
                EMBEDDING_OUTPUT_DIR + f"/all_embeddings_stacked.dat",
                dtype="float32",
                mode="r",
                shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
            )

            mrl_unnormalized_cluster_memmap_path = f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_id}_embeddings_mrl_unnormalized.dat"

            mrl_unnormalized_cluster_memmap = np.memmap(
                mrl_unnormalized_cluster_memmap_path,
                dtype="float32",
                mode="w+",
                shape=(max_cluster_size, EMBEDDING_DIMENSION)
            )

            # Fill with zeros first
            mrl_unnormalized_cluster_memmap[:] = 0.0

            # Copy real embeddings
            if real_size > 0:
                mrl_unnormalized_cluster_memmap[:real_size] = mrl_unnormalized_embeddings[indices]

            mrl_unnormalized_cluster_memmap.flush()

        # Save sentence IDs padded with -1
        padded_sentence_ids = np.full(max_cluster_size, -1, dtype=sentence_ids.dtype)
        if real_size > 0:
            padded_sentence_ids[:real_size] = sentence_ids[indices]

        np.save(
            f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_id}_sentence_ids{"_normalized" if cosine_similarity else ""}.npy",
            padded_sentence_ids
        )

        final_shapes.append(cluster_memmap.shape)

    print("All clusters padded to equal size.")
    print(f"The average distortion to {DATASET_NUM_DOCS*(1+ DOUBLE_ASSIGNMENT_PERCENT/100) / NUM_CLUSTERS} is: {difference / NUM_SUPER_CLUSTERS}")

    metadata = {
        "num_clusters": NUM_SUPER_CLUSTERS,
        "cluster_size": max_cluster_size,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "total_documents": DATASET_NUM_DOCS,
        "clustersize_distortion": difference / NUM_SUPER_CLUSTERS,
    }

    np.save(
        f"{CLUSTERS_OUTPUT_DIR}/cluster_metadata{"_normalized" if cosine_similarity else ""}.npy",
        metadata
    )
    print("\nMetadata saved.")
