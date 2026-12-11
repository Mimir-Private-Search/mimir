import numpy as np
import glob

from wikiQA.parameters import EMBEDDING_OUTPUT_DIR, DATASET_NUM_DOCS, EMBEDDING_DIMENSION


def stack_shard_embeddings():
    embedding_files = sorted(glob.glob(EMBEDDING_OUTPUT_DIR +"/*_embeddings.npy"))
    embedding_files = [f for f in embedding_files if not f.endswith("_normalized_embeddings.npy")]  # drops the normalized_embeddings files
    normalized_embedding_files = sorted(glob.glob(EMBEDDING_OUTPUT_DIR +"/*_normalized_embeddings.npy"))
    id_files = sorted(glob.glob(EMBEDDING_OUTPUT_DIR +"/*_sentence_ids.npy"))
    sentences_files = sorted(glob.glob(EMBEDDING_OUTPUT_DIR +"/*_sentences.npy"))
    print(f"Found {len(embedding_files)} embedding files:\n{embedding_files}")
    print(f"Found {len(normalized_embedding_files)} normalized embedding files:\n{normalized_embedding_files}")
    print(f"Found {len(id_files)} sentence ID files:\n{id_files}")
    print(f"Found {len(sentences_files)} sentences files:\n{sentences_files}")

    print("Calculating total size...")

    # not normalized embeddings
    total_rows = 0
    dim = None

    for f in embedding_files:
        arr = np.load(f, mmap_mode="r")
        total_rows += arr.shape[0]
        dim = arr.shape[1]

    print(f"Total vectors: {total_rows}")
    assert (total_rows == DATASET_NUM_DOCS)
    print(f"Embedding dim: {dim}")
    assert (dim == EMBEDDING_DIMENSION)

    # Create memmap for embeddings
    embeddings_memmap = np.memmap(
        EMBEDDING_OUTPUT_DIR + "/all_embeddings_stacked.dat",
        dtype="float32",
        mode="w+",
        shape=(total_rows, dim)
    )

    # Merge embeddings
    offset = 0
    for f in embedding_files:
        arr = np.load(f)
        rows = arr.shape[0]
        embeddings_memmap[offset:offset+rows] = arr
        offset += rows

    embeddings_memmap.flush()

    # normalized_embeddings
    total_rows = 0
    dim = None

    for f in normalized_embedding_files:
        arr = np.load(f, mmap_mode="r")
        total_rows += arr.shape[0]
        dim = arr.shape[1]

    print(f"Total normalized vectors: {total_rows}")
    assert (total_rows == DATASET_NUM_DOCS)
    print(f"Embedding dim: {dim}")
    assert (dim == EMBEDDING_DIMENSION)

    # Create memmap for embeddings
    normalized_embeddings_memmap = np.memmap(
        EMBEDDING_OUTPUT_DIR + "/all_normalized_embeddings_stacked.dat",
        dtype="float32",
        mode="w+",
        shape=(total_rows, dim)
    )

    # Merge embeddings
    offset = 0
    for f in normalized_embedding_files:
        arr = np.load(f)
        rows = arr.shape[0]
        normalized_embeddings_memmap[offset:offset+rows] = arr
        offset += rows

    normalized_embeddings_memmap.flush()

    # Merge sentence IDs
    all_ids = []
    for f in id_files:
        ids = np.load(f, allow_pickle=True)
        all_ids.extend(ids)

    np.save(EMBEDDING_OUTPUT_DIR + "/all_sentence_ids_stacked.npy", np.array(all_ids))

    # Merge sentences
    all_sentences = []
    for f in sentences_files:
        ids = np.load(f, allow_pickle=True)
        all_sentences.extend(ids)

    np.save(EMBEDDING_OUTPUT_DIR + "/all_sentences_stacked.npy", np.array(all_sentences))

    print("Merge complete.")