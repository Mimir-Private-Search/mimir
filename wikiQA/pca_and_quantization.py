import glob
import os
import shutil
from logging import raiseExceptions
from os import WCONTINUED
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from wikiQA.parameters import PCA_MRL_DIMENSION, EMBEDDING_OUTPUT_DIR, EMBEDDING_PRECISION, CLUSTERS_OUTPUT_DIR, \
    DATASET_NUM_DOCS, EMBEDDING_DIMENSION, PCA_REDUCTION, MRL_TRUNCATION, NORMALIZED_EMBEDDINGS


def run_global_pca(embedding_vectors, memmap, cosine_similarity=True):
    print("Training global PCA...")

    E = embedding_vectors.astype(np.float32)

    pca = PCA(
        n_components=PCA_MRL_DIMENSION,
        svd_solver="randomized",
        random_state=42
    )

    E_reduced = pca.fit_transform(E)

    # Save global PCA
    np.save(f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_components{"_normalized" if cosine_similarity else ""}.npy",
            pca.components_.astype(np.float32))

    np.save(f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_mean{"_normalized" if cosine_similarity else ""}.npy",
            pca.mean_.astype(np.float32))

    print("Global PCA training complete.")

    memmap[:] = E_reduced.astype(np.float32)[:]

    return


def truncate_embeddings(embedding_vectors, memmap, cosine_similarity=NORMALIZED_EMBEDDINGS, batch_size=100000):
    n_docs = embedding_vectors.shape[0]

    print(f"Truncating {n_docs} embeddings to {PCA_MRL_DIMENSION} dims...")
    for start in range(0, n_docs, batch_size):
        end = min(start + batch_size, n_docs)

        # load slice from memmap
        batch = np.array(embedding_vectors[start:end, :PCA_MRL_DIMENSION])

        if cosine_similarity:
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # if norm is 0, do not divide by 0
            batch /= norms

        memmap[start:end] = batch

        if start % (batch_size * 10) == 0:
            print(f"  {end}/{n_docs} done")

    return


def quantize_float_to_integer_vectors(
        embedding_vectors,
        scale=None,
        clip_percentile=80,
        dtype=None
    ):
    embedding_vectors = np.asarray(embedding_vectors)

    # ----- Determine dtype and integer range -----
    if not dtype:
        if EMBEDDING_PRECISION < 8:
            dtype = np.int8
        elif 8 <= EMBEDDING_PRECISION <= 16:
            dtype = np.int16
        else:
            raise ValueError("Use 8 or 16 bit precision.")

    n = EMBEDDING_PRECISION
    qmin = -(2 ** (n - 1))
    qmax =  (2 ** (n - 1)) - 1

    # ----- Compute scale using percentile clipping -----
    if scale is None:
        alpha = np.percentile(np.abs(embedding_vectors), clip_percentile)

        if alpha == 0:
            scale = 1.0
        else:
            scale = qmax / alpha

    # ----- Clip BEFORE scaling -----
    alpha = qmax / scale
    clipped_float = np.clip(embedding_vectors, -alpha, alpha)

    # ----- Scale and round -----
    scaled = np.round(clipped_float * scale)

    # ----- Final integer clipping (safety) -----
    quantized = np.clip(scaled, qmin, qmax).astype(dtype)

    #quantized = (embedding_vectors * 2**EMBEDDING_DIMENSION ).astype(dtype)
    #print(f"Before quantization: {embedding_vectors} After quantization: {quantized}")
    return quantized, scale, dtype


def quantize_clustered_reduced_embeddings(embedding_vectors, scale, dtype=None):

    quantized, _, dtype = quantize_float_to_integer_vectors(embedding_vectors, scale=scale, dtype=dtype)

    return quantized, dtype


def quantize_all_reduced_embeddings(embeddings, cosine_similarity=True):
    quantized, scale, dtype = quantize_float_to_integer_vectors(embeddings)

    np.savez(
        f"{EMBEDDING_OUTPUT_DIR}/quantization_metadata{"_normalized" if cosine_similarity else ""}.npz",
        scale=np.array(scale, dtype=np.float32),
        dtype=np.dtype(dtype).name
    )

    return quantized, dtype

def pca_reduce_embeddings(cosine_similarity=True):

    print("Loading memmap...")
    if cosine_similarity:
        embeddings = np.memmap(
            EMBEDDING_OUTPUT_DIR + "/all_normalized_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
        )
    else:
        embeddings = np.memmap(
            EMBEDDING_OUTPUT_DIR + "/all_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
        )

    # Create a memmap for writing reduced embeddings
    reduced_embeddings_memmap = np.memmap(
            EMBEDDING_OUTPUT_DIR + f"/all_{PCA_MRL_DIMENSION}_pca_reduced_{"normalized_" if cosine_similarity else ""}embeddings_stacked.dat",
            dtype="float32",
            mode="w+",  # write mode
            shape=(DATASET_NUM_DOCS, PCA_MRL_DIMENSION)
    )

    if PCA_MRL_DIMENSION != EMBEDDING_DIMENSION:
        if PCA_REDUCTION:
            run_global_pca(embeddings, memmap=reduced_embeddings_memmap, cosine_similarity=cosine_similarity)
        if MRL_TRUNCATION:
            embeddings = np.memmap(
                EMBEDDING_OUTPUT_DIR + "/all_embeddings_stacked.dat",
                dtype="float32",
                mode="r",
                shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
            )
            truncate_embeddings(embeddings, memmap=reduced_embeddings_memmap, cosine_similarity=cosine_similarity)

    #if PCA_MRL_DIMENSION != EMBEDDING_DIMENSION:
    #    reduced_embeddings_memmap[:] = reduced_embeddings[:]
    else:
        reduced_embeddings_memmap[:] = embeddings[:]
    reduced_embeddings_memmap.flush()

    # quantize reduced embeddings
    if PCA_MRL_DIMENSION != EMBEDDING_DIMENSION:
        quantized_embeddings, dtype = quantize_all_reduced_embeddings(reduced_embeddings_memmap, cosine_similarity=cosine_similarity)
    else:
        quantized_embeddings, dtype = quantize_all_reduced_embeddings(embeddings, cosine_similarity=cosine_similarity)

    # Create a memmap for writing reduced embeddings
    quantized_reduced_embeddings_memmap = np.memmap(
        EMBEDDING_OUTPUT_DIR + f"/all_quantized_{PCA_MRL_DIMENSION}_pca_reduced_{"normalized_" if cosine_similarity else ""}embeddings_stacked.dat",
        dtype=dtype,
        mode="w+",  # write mode
        shape=quantized_embeddings.shape
    )
    quantized_reduced_embeddings_memmap[:] = quantized_embeddings[:]
    quantized_reduced_embeddings_memmap.flush()

    return


def reduce_clustered_embeddings(cosine_similarity=True):

    metadata = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/cluster_metadata{"_normalized" if cosine_similarity else ""}.npy",
        allow_pickle=True
    ).item()

    cluster_size = metadata["cluster_size"]
    dim = metadata["embedding_dimension"]

    # load quantization data
    quantization_metadata = np.load(
        f"{EMBEDDING_OUTPUT_DIR}/quantization_metadata{"_normalized" if cosine_similarity else ""}.npz")
    scale = quantization_metadata["scale"].item()
    dtype = np.dtype(quantization_metadata["dtype"].item())

    # copy quantization files to cluster directory
    files_to_copy = [
        f"{EMBEDDING_OUTPUT_DIR}/quantization_metadata{"_normalized" if cosine_similarity else ""}.npz",
    ]
    for src in files_to_copy:
        dst = os.path.join(CLUSTERS_OUTPUT_DIR, os.path.basename(src))
        shutil.copy2(src, dst)  # preserves metadata

    if PCA_REDUCTION:
        if not os.path.exists(f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_components{"_normalized" if cosine_similarity else ""}.npy"):
            raiseExceptions("run `pca_reduce_embeddings first` with fitting cosine_similarity.")

        print("Loading pca and quantization data...")

        components = np.load(f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_components{"_normalized" if cosine_similarity else ""}.npy")
        mean = np.load(f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_mean{"_normalized" if cosine_similarity else ""}.npy")

        # copy pca and quantization files to cluster directory
        files_to_copy = [
            f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_components{"_normalized" if cosine_similarity else ""}.npy",
            f"{EMBEDDING_OUTPUT_DIR}/global_{PCA_MRL_DIMENSION}_pca_mean{"_normalized" if cosine_similarity else ""}.npy",
        ]

        for src in files_to_copy:
            dst = os.path.join(CLUSTERS_OUTPUT_DIR, os.path.basename(src))
            shutil.copy2(src, dst)  # preserves metadata

    for index, cluster_file in enumerate(sorted(glob.glob(CLUSTERS_OUTPUT_DIR +f"/*_embeddings{"_normalized" if cosine_similarity else ""}.dat"))):
        cluster_path = Path(cluster_file)

        embeddings = np.memmap(
            cluster_file,
            dtype="float32",
            mode="r",
            shape=(cluster_size, dim)
        )

        # Create a memmap for writing reduced embeddings
        reduced_embeddings_memmap = np.memmap(
            cluster_path.with_name(f"{cluster_path.stem}_{PCA_MRL_DIMENSION}_pca_reduced.dat"),
            # cluster_path.step contains {"_normalized" if cosine_similarity else ""}
            dtype="float32",
            mode="w+",  # write mode
            shape=(cluster_size, PCA_MRL_DIMENSION)
        )

        if PCA_REDUCTION:
            reduced_embeddings = (embeddings - mean) @ components.T
            reduced_embeddings_memmap[:] = reduced_embeddings[:]

        if MRL_TRUNCATION:
            embeddings = np.memmap(
                cluster_file.replace("_normalized","_mrl_unnormalized"),  #f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_id}_embeddings_mrl_unnormalized.dat"
                dtype="float32",
                mode="r",
                shape=(cluster_size, dim)
            )
            truncate_embeddings(embeddings, memmap=reduced_embeddings_memmap, cosine_similarity=cosine_similarity)

        reduced_embeddings_memmap.flush()

        # quantize embeddings
        quantized_embeddings, dtype = quantize_clustered_reduced_embeddings(reduced_embeddings_memmap, scale, dtype=dtype)
        # Create a memmap for writing reduced embeddings
        quantized_reduced_embeddings_memmap = np.memmap(
            cluster_path.with_name(f"{cluster_path.stem}_{PCA_MRL_DIMENSION}_pca_reduced_quantized.dat"),  # cluster_path.step contains {"_normalized" if cosine_similarity else ""}
            dtype=dtype,
            mode="w+",  # write mode
            shape=quantized_embeddings.shape
        )
        quantized_reduced_embeddings_memmap[:] = quantized_embeddings[:]
        quantized_reduced_embeddings_memmap.flush()

    print("Reduced and quantized embeddings for all clusters.")

    return
