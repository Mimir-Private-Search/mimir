"""
clusters.py
"""

import os

import numpy as np
import faiss

from wikiQA.parameters import EMBEDDING_OUTPUT_DIR, KMEANS_N_ITER, KMEANS_N_REDO, \
    NUM_CLUSTERS, CLUSTERS_OUTPUT_DIR, DOUBLE_ASSIGNMENT_PERCENT, DATASET_NUM_DOCS, NUM_FINE_CLUSTERS, \
    EMBEDDING_DIMENSION, MRL_TRUNCATION, NORMALIZED_EMBEDDINGS

NUM_SUPER_CLUSTERS = NUM_CLUSTERS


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

    print("Starting FAISS KMeans clustering...")
    kmeans = faiss.Kmeans(
        EMBEDDING_DIMENSION,
        NUM_FINE_CLUSTERS,
        niter=KMEANS_N_ITER,
        nredo=KMEANS_N_REDO,
        verbose=True,
        gpu=True,  # set True if GPU available
        seed = 42
    )

    # TODO maybe train on a subset if corpus is too large
    kmeans.train(embeddings)

    # save centroids
    fine_clusters_centroids = kmeans.centroids
    np.save(CLUSTERS_OUTPUT_DIR + f"/centroids{"_normalized" if cosine_similarity else ""}.npy", fine_clusters_centroids)
    print(f"centroids: {fine_clusters_centroids}")

    print("Assigning cluster labels...")
    number_cluster_assignments = 1 if DOUBLE_ASSIGNMENT_PERCENT == 0 else 2
    distances, labels = kmeans.index.search(embeddings, number_cluster_assignments)

    # for double assignment
    if DOUBLE_ASSIGNMENT_PERCENT != 0:
        margin = distances[:, 0] - distances[:, 1]
        threshold = np.percentile(margin, DOUBLE_ASSIGNMENT_PERCENT)
        double_assign_mask = margin <= threshold

    fine_clusters_assignments = [[] for _ in range(NUM_FINE_CLUSTERS)]

    for i in range(len(embeddings)):
        primary = labels[i, 0]
        fine_clusters_assignments[primary].append(i)

        if DOUBLE_ASSIGNMENT_PERCENT != 0 and double_assign_mask[i]:
            secondary = labels[i, 1]
            fine_clusters_assignments[secondary].append(i)

    print("Grouping fine clusters into superclusters of equal size...")
    NUM_SUPER_CLUSTERS = NUM_CLUSTERS  # final number of sets

    fine_cluster_sizes = np.array([
        len(c) for c in fine_clusters_assignments
    ])
    print(f"fine_cluster_sizes: {fine_cluster_sizes}")

    kmeans_super = faiss.Kmeans(
        EMBEDDING_DIMENSION,
        NUM_SUPER_CLUSTERS,
        niter=50,
        nredo=5,
        verbose=True,
        gpu=True,
        seed=42
    )

    kmeans_super.train(fine_clusters_centroids)

    _, fine_to_super = kmeans_super.index.search(
        fine_clusters_centroids, 1
    )
    fine_to_super = fine_to_super.reshape(-1)

    # Compute initial supercluster sizes
    supercluster_sizes = np.zeros(NUM_SUPER_CLUSTERS, dtype=int)

    for fine_id, super_id in enumerate(fine_to_super):
        supercluster_sizes[super_id] += fine_cluster_sizes[fine_id]

    # Greedy rebalance on fine-cluster level
    target_size = DATASET_NUM_DOCS // NUM_SUPER_CLUSTERS

    # sort fine clusters by size descending
    sorted_fine_ids = np.argsort(-fine_cluster_sizes)

    # reset assignments
    supercluster_sizes[:] = 0
    fine_to_super_balanced = np.zeros_like(fine_to_super)

    for fine_id in sorted_fine_ids:
        # assign to currently smallest supercluster
        target_super = np.argmin(supercluster_sizes)
        fine_to_super_balanced[fine_id] = target_super
        supercluster_sizes[target_super] += fine_cluster_sizes[fine_id]

    np.save(
        f"{CLUSTERS_OUTPUT_DIR}/fine_to_supercluster_mapping{"_normalized" if cosine_similarity else ""}.npy",
        fine_to_super_balanced
    )
    print(f"fine_to_super_balanced: {fine_to_super_balanced[::-1]}")

    # Build final supercluster document lists
    cluster_assignments = [[] for _ in range(NUM_SUPER_CLUSTERS)]

    for fine_id, super_id in enumerate(fine_to_super_balanced):
        cluster_assignments[super_id].extend(
            fine_clusters_assignments[fine_id]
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

        # Save sentences is not used, but may be for setup of PIR
        #padded_sentences = np.full(max_cluster_size, "", dtype=object)
        #if real_size > 0:
        #    padded_sentences[:real_size] = all_sentences[indices]

        #np.save(
        #    f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_id}_sentences{'_normalized' if cosine_similarity else ''}.npy",
        #    padded_sentences
        #)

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