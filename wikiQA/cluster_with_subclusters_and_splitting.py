
"""
clusters.pyThis code takes all embedding vectors, and clusters it into SUB_CLUSTERS many clusters. if those clusters
already contain more elements, than NUM_DOCS/NUM_CLUSTERS, they will be immediately split into smaller clusters. After,
the subclusters will be merged together into NUM_CLUSTERS superclusters of roughly NUM_DOCS/NUM_CLUSTERS size.
"""

import os
from collections import deque

import numpy as np
import faiss

from wikiQA.parameters import EMBEDDING_OUTPUT_DIR, KMEANS_N_ITER, KMEANS_N_REDO, \
    NUM_CLUSTERS, CLUSTERS_OUTPUT_DIR, DOUBLE_ASSIGNMENT_PERCENT, DATASET_NUM_DOCS, NUM_FINE_CLUSTERS, \
    EMBEDDING_DIMENSION, MRL_TRUNCATION, NORMALIZED_EMBEDDINGS

NUM_SUPER_CLUSTERS = NUM_CLUSTERS


def split_oversized_clusters(embeddings, fine_clusters_assignments, fine_clusters_centroids, target_size):
    to_process = deque(zip(fine_clusters_assignments, fine_clusters_centroids))
    final_assignments = []
    final_centroids = []

    while to_process:
        indices, centroid = to_process.popleft()

        if len(indices) <= target_size or len(indices) <= 1:
            final_assignments.append(indices)
            final_centroids.append(centroid)
            continue

        print(f"cluster needs to be split, as it has length {len(indices)}")
        sub_embeddings = embeddings[indices]
        indices = np.array(indices)

        km = faiss.Kmeans(embeddings.shape[1], 2, niter=25, nredo=3, verbose=False, gpu=True, seed=42)
        km.train(sub_embeddings)
        _, sub_labels = km.index.search(sub_embeddings, 1)
        sub_labels = sub_labels.reshape(-1)

        part0 = indices[sub_labels == 0].tolist()
        part1 = indices[sub_labels == 1].tolist()

        # If k-means fails to make real progress (one side empty, or barely
        # smaller than the original), fall back to a guaranteed median split
        # along the direction of largest spread. This can't get stuck: it
        # always yields two non-empty, roughly equal halves by construction.
        min_side = min(len(part0), len(part1))
        if min_side == 0:
            print(f"  k-means produced a degenerate split (sizes {len(part0)}/{len(part1)}); "
                  f"falling back to median split")

            centered = sub_embeddings - sub_embeddings.mean(axis=0)
            # top principal direction via power iteration (cheap, no full SVD needed)
            cov = centered.T @ centered
            direction = np.random.default_rng(42).normal(size=cov.shape[0])
            for _ in range(50):
                direction = cov @ direction
                direction /= np.linalg.norm(direction) + 1e-12

            projections = centered @ direction
            order = np.argsort(projections)
            mid = len(order) // 2

            part0 = indices[order[:mid]].tolist()
            part1 = indices[order[mid:]].tolist()

            centroid0 = sub_embeddings[order[:mid]].mean(axis=0)
            centroid1 = sub_embeddings[order[mid:]].mean(axis=0)
        else:
            centroid0 = km.centroids[0]
            centroid1 = km.centroids[1]

        if len(part0) > 0:
            to_process.append((part0, centroid0))
        if len(part1) > 0:
            to_process.append((part1, centroid1))

    return final_assignments, final_centroids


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
        seed=42
    )

    # TODO maybe train on a subset if corpus is too large
    kmeans.train(embeddings)

    # save centroids (may still be reassigned below if splitting occurs)
    fine_clusters_centroids = kmeans.centroids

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

    # Split any fine cluster that's already too big to end up in a
    # balanced supercluster, before grouping.
    NUM_SUPER_CLUSTERS = NUM_CLUSTERS  # final number of sets
    split_target_size = DATASET_NUM_DOCS * (1 + DOUBLE_ASSIGNMENT_PERCENT / 100) / NUM_SUPER_CLUSTERS

    fine_clusters_assignments, fine_clusters_centroids_list = split_oversized_clusters(
        embeddings, fine_clusters_assignments, fine_clusters_centroids, split_target_size
    )
    fine_clusters_centroids = np.array(fine_clusters_centroids_list, dtype="float32")

    np.save(CLUSTERS_OUTPUT_DIR + f"/centroids{"_normalized" if cosine_similarity else ""}.npy", fine_clusters_centroids)

    print("Grouping fine clusters into superclusters of equal size...")

    fine_cluster_sizes = np.array([
        len(c) for c in fine_clusters_assignments
    ])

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
