import os

import csv
import sys
csv.field_size_limit(sys.maxsize)

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from wikiQA.parameters import EMBEDDING_OUTPUT_DIR, EMBEDDING_MODEL, SHARD_OUTPUT_DIR, DATASET_LABEL, EMBEDDING_DIMENSION


def create_embeddings_for_shard(shard_index, model=None, batch_size=64, device=None):
    # create output directory
    os.makedirs(EMBEDDING_OUTPUT_DIR, exist_ok=True)

    if not model:
        import subprocess
        import torch

        def gpu_has_enough_free_memory(min_free_mb=8000):
            try:
                result = subprocess.check_output([
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,nounits,noheader"
                ])
                free_mb = int(result.decode().strip().split("\n")[0])
                return free_mb > min_free_mb
            except Exception:
                return False

        if device is None:
            device = "cuda" if gpu_has_enough_free_memory() else "cpu"  # "None" might have to be set to "cpu" to really default to the cpu on the server, but then it does not work on my mac

        print(f"Using device: {device}")

        model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=device
        )
        model.max_seq_length = 512

    sentence_ids = []
    sentences = []
    sentence_urls = []

    input_file = SHARD_OUTPUT_DIR + '/shard_' + str(shard_index) + '.tsv'
    print(f"Reading shard file: {input_file}")

    with open(input_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            sentence_ids.append(row["SentenceID"])
            try:  # for msmarco dataset
                sentence_urls.append(row["SentenceURL"])
                sentences.append(row["Sentence"])
            except KeyError:  # for WikiQA dataset
                sentences.append(row["Sentence"])

    num_sentences = len(sentences)
    print(f"Loaded {num_sentences} sentences.")

    embeddings = np.empty(
        (num_sentences, EMBEDDING_DIMENSION),
        dtype=np.float32
    )

    normalized_embeddings = np.empty(
        (num_sentences, EMBEDDING_DIMENSION),
        dtype=np.float32
    )

    print("Encoding batches...")

    for start_idx in tqdm(range(0, len(sentences), batch_size)):
        end_idx = min(start_idx + batch_size, num_sentences)

        batch = sentences[start_idx:end_idx]

        emb = model.encode(
            batch,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,  # IMPORTANT for dot product search
            show_progress_bar=False
        ).astype(np.float32)

        """normalized_emb = model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True,  # IMPORTANT for cosine-similarity search
            show_progress_bar=True
        )"""
        norms = np.linalg.norm(
            emb,
            axis=1,
            keepdims=True
        )

        normalized_emb = emb / (norms + 1e-9)

        embeddings[start_idx:end_idx] = emb
        normalized_embeddings[start_idx:end_idx] = normalized_emb

        del emb
        del normalized_emb
        del norms

        if device == "cuda" and start_idx % (batch_size * 20) == 0:
            import torch
            torch.cuda.empty_cache()

    #embeddings = np.vstack(embeddings).astype("float32")
    #normalized_embeddings = np.vstack(normalized_embeddings).astype("float32")

    print(f"Embeddings shape: {embeddings.shape}")

    # Save outputs
    np.save(f"{EMBEDDING_OUTPUT_DIR + '/shard_' + str(shard_index)}_embeddings.npy", embeddings)
    np.save(f"{EMBEDDING_OUTPUT_DIR + '/shard_' + str(shard_index)}_normalized_embeddings.npy", normalized_embeddings)
    np.save(f"{EMBEDDING_OUTPUT_DIR + '/shard_' + str(shard_index)}_sentence_ids.npy", np.array(sentence_ids))
    if DATASET_LABEL == "MSMarco":
        np.save(f"{EMBEDDING_OUTPUT_DIR + '/shard_' + str(shard_index)}_sentences.npy", np.array(sentence_urls))
    else:  # for WikiQA
        np.save(f"{EMBEDDING_OUTPUT_DIR + '/shard_' + str(shard_index)}_sentences.npy", np.array(sentences))

    print("Saved embeddings and sentence IDs.")
