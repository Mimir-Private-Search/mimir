"""
benchmark_search_quality.py
"""
import argparse
import csv
import inspect
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from wikiQA.parameters import DATASET_NUM_DOCS, EMBEDDING_DIMENSION, EMBEDDING_OUTPUT_DIR, EMBEDDING_MODEL, \
    DATASET_LABEL, EMBEDDING_MODEL_LABEL, PCA_MRL_DIMENSION, EMBEDDING_PRECISION, NUM_CLUSTERS, \
    NUM_FINE_CLUSTERS, DOUBLE_ASSIGNMENT_PERCENT, CLUSTERS_OUTPUT_DIR, NUM_BENCHMARK_QUERIES, NORMALIZED_EMBEDDINGS, \
    PCA_REDUCTION, MRL_TRUNCATION
from wikiQA.pca_and_quantization import quantize_float_to_integer_vectors


def encode_query(query_text, model, cosine_similarity=True):
    #query_text = 'age requirements for name change'
    #print("query_text repr", repr(query_text))
    #print("query_text hex repr", query_text.encode('utf-8').hex())
    model.max_seq_length = 512
    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        batch_size=1,
        #normalize_embeddings=False,  # always raw, normalize manually below
        show_progress_bar=False
    )
    if cosine_similarity:
        norm = np.linalg.norm(query_embedding)
        query_embedding = query_embedding / (norm + 1e-9)
    #print(f"The query embedding is {query_embedding}")
    return query_embedding[0]


def pca_reduce(embedding_vector, model_label=EMBEDDING_MODEL_LABEL, pca_dimension=PCA_MRL_DIMENSION, embedding_dir=None, cosine_similarity=True):
    if not embedding_dir:
        embedding_dir = EMBEDDING_OUTPUT_DIR

    # if PCA reduction performed, then the vector is already normalized
    if PCA_REDUCTION:
        components = np.load(f"{embedding_dir}/global_{pca_dimension}_pca_components{"_normalized" if cosine_similarity else ""}.npy")
        mean = np.load(f"{embedding_dir}/global_{pca_dimension}_pca_mean{"_normalized" if cosine_similarity else ""}.npy")

        return (embedding_vector - mean) @ components.T

    if MRL_TRUNCATION:
        # truncate vector
        truncated_vector = embedding_vector[:pca_dimension]

        if cosine_similarity:
            norm = np.linalg.norm(truncated_vector)
            truncated_vector = truncated_vector / (norm + 1e-9)

        return truncated_vector

    assert False, "pca_reduce() called with neither PCA reduction nor MRL truncation enabled."

def search_query_floats(query_vector, embeddings, top_k=100):
    #print(f"my q_embs_0: {query_vector}")
    #print("my norm q_embs:", np.linalg.norm(query_vector))
    #print(f"my p_embs_0: {embeddings[0]}")
    #print("my norm p_embs_0:", [np.linalg.norm(embeddings[i]) for i in range(len(embeddings))])

    scores = embeddings @ query_vector
    #print(f"my scores: {scores}")
    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    #print(f"my top 100 scores: {scores[top_indices]}")
    #print(f"top 100 scores: {np.sort(scores[top_indices])}")
    #print(f"my top indices: {np.argsort(scores[top_indices])}")
    #print(f"my top indices: {np.argpartition(scores, -top_k)[-top_k:]}")
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    return top_indices

def search_query_ints(query_vector, embeddings, top_k=100):
    # cast to int32 BEFORE matmul
    scores = embeddings.astype(np.int64) @ query_vector.astype(np.int64)

    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    return top_indices


def evaluate_mrr_for_bruteforce(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=EMBEDDING_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {model}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    print("Loading embeddings...")
    embedding_dir = EMBEDDING_OUTPUT_DIR
    print(embedding_dir)
    if cosine_similarity:
        embeddings = np.memmap(
            embedding_dir + "/all_normalized_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, emb_dimension)
        )
    else:
        print(f"We are checking embeddings in {embedding_dir + "/all_embeddings_stacked.dat"}")# dot-product uses not normalized embeddings
        embeddings = np.memmap(
            embedding_dir + "/all_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, emb_dimension)
        )

    print("Loading sentence IDs...")
    sentence_ids = np.load(
        embedding_dir + "/all_sentence_ids_stacked.npy",
        allow_pickle=True
    )

    #print("Loading sentences...")
    #all_sentences = np.load(
    #    embedding_dir + "/all_sentences_stacked.npy",
    #    allow_pickle=True
    #)

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():
        #print(f"{question_id} - {question_text}: {correct_sentence_ids}")

        #if "disneyland" not in question_text:
        #    continue

        query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        #print(model_obj.encode(['age requirements for name change'], batch_size=1,
        #                   show_progress_bar=True, convert_to_numpy=True))
        #q_embs = model_obj.encode([question_text for (question_id, question_text), _ in question_to_answers_dict.items()], batch_size=1,
        #                      show_progress_bar=True, convert_to_numpy=True)
        #for ind, q in enumerate(q_embs):
        #    print(f"{ind}:{q_embs}")
        #print(f"query text:{question_text}")
        #top_indices = search_query_floats(q_embs[i], embeddings, top_k)
        top_indices = search_query_floats(query_vector, embeddings, top_k)
        #print(f"my top indices sorted: {top_indices}")

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                #found_sentence = all_sentences[idx]

                #print(f"For question {question_id}, RR@{rank+1}: {rr:.4f}")
                #print(f"Question: {question_text}")
                #print(f"Retrieved sentence: {found_sentence}")
                #print(f"Correct ID: {sentence_ids[idx]}")
                #print("-" * 80)
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")
        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr


def evaluate_mrr_for_pca(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=PCA_MRL_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {EMBEDDING_MODEL}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    print("Loading normalized and pca reduced embeddings...")
    if cosine_similarity:
        embeddings = np.memmap(
                EMBEDDING_OUTPUT_DIR + f"/all_{emb_dimension}_pca_reduced_normalized_embeddings_stacked.dat",
                dtype="float32",
                mode="r",
                shape=(DATASET_NUM_DOCS, emb_dimension)
            )
    else:
        embeddings = np.memmap(
            EMBEDDING_OUTPUT_DIR + f"/all_{emb_dimension}_pca_reduced_embeddings_stacked.dat",
            dtype="float32",
            mode="r",
            shape=(DATASET_NUM_DOCS, emb_dimension)
        )

    print("Loading sentence IDs...")
    sentence_ids = np.load(
        EMBEDDING_OUTPUT_DIR + "/all_sentence_ids_stacked.npy",
        allow_pickle=True
    )

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():

        if emb_dimension == EMBEDDING_DIMENSION:
            reduced_query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        else:
            if PCA_REDUCTION:
                query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
                reduced_query_vector = pca_reduce(query_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)
            if MRL_TRUNCATION:
                query_vector = encode_query(question_text, model_obj, cosine_similarity=False)
                reduced_query_vector = pca_reduce(query_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)

        top_indices = search_query_floats(reduced_query_vector, embeddings, top_k)

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                print(f"For question {question_id}, RR@{rank}: {rr:.4f} -- {question_text}")
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")

        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr


def evaluate_mrr_for_pca_and_quantization(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=PCA_MRL_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {EMBEDDING_MODEL}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    print("Loading normalized, pca reduced and to integers quantized embeddings...")
    embedding_dir = EMBEDDING_OUTPUT_DIR
    quantization_metadata = np.load(f"{EMBEDDING_OUTPUT_DIR}/quantization_metadata{"_normalized" if cosine_similarity else ""}.npz")
    scale = quantization_metadata["scale"].item()
    dtype = np.dtype(quantization_metadata["dtype"].item())
    print(quantization_metadata["dtype"].item())
    if cosine_similarity:
        embeddings = np.memmap(
                embedding_dir + f"/all_quantized_{emb_dimension}_pca_reduced_normalized_embeddings_stacked.dat",
                dtype=dtype,
                mode="r",
                shape=(DATASET_NUM_DOCS, emb_dimension))
    else:
        embeddings = np.memmap(
            embedding_dir + f"/all_quantized_{emb_dimension}_pca_reduced_embeddings_stacked.dat",
            dtype=dtype,
            mode="r",
            shape=(DATASET_NUM_DOCS, emb_dimension))

    print("Loading sentence IDs...")
    sentence_ids = np.load(
        embedding_dir + "/all_sentence_ids_stacked.npy",
        allow_pickle=True
    )

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():

        if emb_dimension == EMBEDDING_DIMENSION:
            reduced_query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        else:
            if PCA_REDUCTION:
                query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
                reduced_query_vector = pca_reduce(query_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)
            if MRL_TRUNCATION:
                query_vector = encode_query(question_text, model_obj, cosine_similarity=False)
                reduced_query_vector = pca_reduce(query_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)

        quantized_query_vector, _, _ = quantize_float_to_integer_vectors(reduced_query_vector, scale)

        top_indices = search_query_ints(quantized_query_vector, embeddings, top_k)

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                print(f"For question {question_id}, RR@{rank}: {rr:.4f} -- {question_text}")
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")

        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr


def evaluate_mrr_for_bruteforce_clustering(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=EMBEDDING_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {model}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    metadata = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/cluster_metadata{"_normalized" if cosine_similarity else ""}.npy",
        allow_pickle=True
    ).item()

    num_clusters = metadata["num_clusters"]
    cluster_size = metadata["cluster_size"]
    dim = metadata["embedding_dimension"]
    cluster_size_distortion = metadata["clustersize_distortion"]

    print("Loading clustering hierarchy...")
    fine_centroids = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/centroids{"_normalized" if cosine_similarity else ""}.npy"
    )

    fine_to_super = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/fine_to_supercluster_mapping{"_normalized" if cosine_similarity else ""}.npy"
    )

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():

        query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)

        # search for closest centroid of fine clusters
        dists = np.linalg.norm(fine_centroids - query_vector, axis=1)
        closest_fine_cluster_id = np.argmin(dists)

        # search for cluster index of super clusters
        cluster_index = fine_to_super[closest_fine_cluster_id]

        # load embeddings from cluster
        print("Loading embeddings...")
        embeddings = np.memmap(
            f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_index}_embeddings{"_normalized" if cosine_similarity else ""}.dat",
            dtype="float32",
            mode="r",
            shape=(cluster_size, dim)
        )

        print(f"Embedding output directory = {CLUSTERS_OUTPUT_DIR}/cluster_{cluster_index}_embeddings{"_normalized" if cosine_similarity else ""}.dat")
        top_indices = search_query_floats(query_vector, embeddings, top_k)

        # load sentences from cluster
        print("Loading sentence IDs...")
        sentence_ids = np.load(
            f"{CLUSTERS_OUTPUT_DIR}/cluster_{cluster_index}_sentence_ids{"_normalized" if cosine_similarity else ""}.npy",
            allow_pickle=True
        )

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                print(f"For question {question_id}, RR@{rank}: {rr:.4f} -- {question_text}")
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")

        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr, cluster_size, cluster_size_distortion


def evaluate_mrr_for_clustering_and_pca(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=PCA_MRL_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {model}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    metadata = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/cluster_metadata{"_normalized" if cosine_similarity else ""}.npy",
        allow_pickle=True
    ).item()

    num_clusters = metadata["num_clusters"]
    cluster_size = metadata["cluster_size"]
    dim = metadata["embedding_dimension"]
    cluster_size_distortion = metadata["clustersize_distortion"]

    print("Loading clustering hierarchy...")
    fine_centroids = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/centroids{"_normalized" if cosine_similarity else ""}.npy"
    )

    fine_to_super = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/fine_to_supercluster_mapping{"_normalized" if cosine_similarity else ""}.npy"
    )

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():

        query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        assert(len(query_vector)==dim)

        if emb_dimension == EMBEDDING_DIMENSION:
            reduced_query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        else:
            if PCA_REDUCTION:
                q_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
                reduced_query_vector = pca_reduce(q_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)
            if MRL_TRUNCATION:
                q_vector = encode_query(question_text, model_obj, cosine_similarity=False)
                reduced_query_vector = pca_reduce(q_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)

        # search for closest centroid of fine clusters
        dists = np.linalg.norm(fine_centroids - query_vector, axis=1)
        closest_fine_cluster_id = np.argmin(dists)

        # search for cluster index of super clusters
        cluster_index = fine_to_super[closest_fine_cluster_id]

        # load embeddings from cluster
        print("Loading embeddings...")
        embeddings = np.memmap(
            CLUSTERS_OUTPUT_DIR + f"/cluster_{cluster_index}_embeddings{"_normalized" if cosine_similarity else ""}_{PCA_MRL_DIMENSION}_pca_reduced.dat",
            dtype="float32",
            mode="r",
            shape=(cluster_size, len(reduced_query_vector))
        )

        top_indices = search_query_floats(reduced_query_vector, embeddings, top_k)

        # load senteces from cluster
        print("Loading sentence IDs...")
        sentence_ids = np.load(
            CLUSTERS_OUTPUT_DIR + f"/cluster_{cluster_index}_sentence_ids{"_normalized" if cosine_similarity else ""}.npy",
            allow_pickle=True
        )

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                print(f"For question {question_id}, RR@{rank}: {rr:.4f} -- {question_text}")
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")

        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr, cluster_size, cluster_size_distortion


def evaluate_mrr_for_clustering_and_pca_and_quantization(question_to_answers_dict, top_k=100, model_label=EMBEDDING_MODEL_LABEL, model=EMBEDDING_MODEL, emb_dimension=PCA_MRL_DIMENSION, cosine_similarity=True):

    print(f"Loading model hugging-face model {model}...")
    model_obj = SentenceTransformer(
        model,
    )
    model_obj.max_seq_length = 512

    metadata = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/cluster_metadata{"_normalized" if cosine_similarity else ""}.npy",
        allow_pickle=True
    ).item()

    num_clusters = metadata["num_clusters"]
    cluster_size = metadata["cluster_size"]
    dim = metadata["embedding_dimension"]
    cluster_size_distortion = metadata["clustersize_distortion"]

    print("Loading clustering hierarchy...")
    fine_centroids = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/centroids{"_normalized" if cosine_similarity else ""}.npy"
    )

    fine_to_super = np.load(
        f"{CLUSTERS_OUTPUT_DIR}/fine_to_supercluster_mapping{"_normalized" if cosine_similarity else ""}.npy"
    )

    print("Loading normalized, pca reduced and to integers quantized embeddings...")
    quantization_metadata = np.load(f"{CLUSTERS_OUTPUT_DIR}/quantization_metadata{"_normalized" if cosine_similarity else ""}.npz")
    scale = quantization_metadata["scale"].item()
    dtype = np.dtype(quantization_metadata["dtype"].item())

    reciprocal_ranks = []

    for (question_id, question_text), correct_sentence_ids in question_to_answers_dict.items():

        query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        assert(len(query_vector)==dim)

        if emb_dimension == EMBEDDING_DIMENSION:
            reduced_query_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
        else:
            if PCA_REDUCTION:
                q_vector = encode_query(question_text, model_obj, cosine_similarity=cosine_similarity)
                reduced_query_vector = pca_reduce(q_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)
            if MRL_TRUNCATION:
                q_vector = encode_query(question_text, model_obj, cosine_similarity=False)
                reduced_query_vector = pca_reduce(q_vector, model_label=model_label, pca_dimension=emb_dimension, cosine_similarity=cosine_similarity)
        assert(len(reduced_query_vector)==emb_dimension)

        quantized_query_vector, _, _ = quantize_float_to_integer_vectors(reduced_query_vector, scale, dtype=dtype)

        # search for closest centroid of fine clusters
        dists = np.linalg.norm(fine_centroids - query_vector, axis=1)
        closest_fine_cluster_id = np.argmin(dists)

        # search for cluster index of super clusters
        cluster_index = fine_to_super[closest_fine_cluster_id]

        # load embeddings from cluster
        # load embeddings from cluster
        print("Loading embeddings...")
        embeddings = np.memmap(
            CLUSTERS_OUTPUT_DIR + f"/cluster_{cluster_index}_embeddings{"_normalized" if cosine_similarity else ""}_{PCA_MRL_DIMENSION}_pca_reduced_quantized.dat",
            dtype=dtype,
            mode="r",
            shape=(cluster_size, len(reduced_query_vector))
        )

        top_indices = search_query_floats(reduced_query_vector, embeddings, top_k)

        # load senteces from cluster
        print("Loading sentence IDs...")
        sentence_ids = np.load(
            CLUSTERS_OUTPUT_DIR + f"/cluster_{cluster_index}_sentence_ids{"_normalized" if cosine_similarity else ""}.npy",
            allow_pickle=True
        )

        rr = 0.0

        for rank, idx in enumerate(top_indices):
            if sentence_ids[idx] in correct_sentence_ids:
                rr = 1.0 / (rank + 1)
                print(f"For question {question_id}, RR@{rank}: {rr:.4f} -- {question_text}")
                break
        if rr == 0.0:
            print(f"######### For question {question_id}, no relevant answer found.")

        reciprocal_ranks.append(rr)

    mrr = np.mean(reciprocal_ranks)

    print(f"\nMRR@{top_k}: {mrr:.4f}")

    return mrr, cluster_size, cluster_size_distortion

def load_WikiQA_queries():

    from wikiQA.parameters import DATASET_QA_FILE

    # load QA dataset
    question_to_answers = defaultdict(set)

    with open(DATASET_QA_FILE, newline='', encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, delimiter="\t")

        for row in reader:
            question_id = row["QuestionID"]
            question_text = row["Question"]
            sentence_id = row["SentenceID"]

            question_to_answers[(question_id, question_text)].add(sentence_id)

    return question_to_answers


def load_MSMarco_queries(num_queries=NUM_BENCHMARK_QUERIES):

    from wikiQA.parameters import DATASET_QUERIES_FILE, DATASET_ANSWERS_FILE

    question_to_answers = defaultdict(set)

    # Step 1: QueryID → Question laden
    id_to_question = {}

    with open(DATASET_QUERIES_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if num_queries is not None and i >= num_queries:
                break

            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue

            query_id, question_text = parts
            id_to_question[query_id] = question_text

    # Step 2: Qrels (Query → DocID) mappen
    with open(DATASET_ANSWERS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue

            query_id = parts[0]
            doc_id = parts[2]

            if query_id in id_to_question:
                question_text = id_to_question[query_id]
                question_to_answers[(query_id, question_text)].add(doc_id)

    return question_to_answers


def benchmark_all(all=False, brutefore=False, pca=False, pca_and_quant=False, clustering=False, clustering_and_pca=False, clustering_and_pca_and_quant=False):

    if "WikiQA" in DATASET_LABEL:
        question_to_answers = load_WikiQA_queries()
    if "MSMarco" in DATASET_LABEL:
        question_to_answers = load_MSMarco_queries()

    print(f"Total questions: {len(question_to_answers)}")

    # run all benchmarks

    # benchmark brute-force for different models
    # TODO check if directory with embeddings exists
    if all or brutefore:
        mrr_bruteforce_dotproduct = evaluate_mrr_for_bruteforce(question_to_answers, cosine_similarity=False)
        mrr_bruteforce_cosinesimilarity = evaluate_mrr_for_bruteforce(question_to_answers, cosine_similarity=True)
    if all or pca:
        mrr_bruteforce_pca = evaluate_mrr_for_pca(question_to_answers, cosine_similarity=NORMALIZED_EMBEDDINGS)
    if all or pca_and_quant:
        mrr_bruteforce_pca_quantized = evaluate_mrr_for_pca_and_quantization(question_to_answers, cosine_similarity=NORMALIZED_EMBEDDINGS)
    if all or clustering:
        mrr_clustering_dotproduct, cluster_size_clustering, distortion_minilm_dotproduct_clustering = evaluate_mrr_for_bruteforce_clustering(question_to_answers, cosine_similarity=NORMALIZED_EMBEDDINGS)
    if all or clustering_and_pca:
        mrr_clustering_pca, cluster_size_clustering_pca, distortion_minilm_dotproduct_clustering_pca = evaluate_mrr_for_clustering_and_pca(question_to_answers, cosine_similarity=NORMALIZED_EMBEDDINGS)
    if all or clustering_and_pca_and_quant:
        mrr_clustering_pca_quantized, cluster_size_clustering_pca_quantized, distortion_minilm_dotproduct_clustering_pca_quantized = evaluate_mrr_for_clustering_and_pca_and_quantization(question_to_answers, cosine_similarity=NORMALIZED_EMBEDDINGS)

    if all or brutefore:
        print(f"{DATASET_LABEL} MRR@100 for dot-product search ({EMBEDDING_MODEL_LABEL}): {mrr_bruteforce_dotproduct:.4f}")
        print(f"{DATASET_LABEL} MRR@100 for cosine-similarity search ({EMBEDDING_MODEL_LABEL}): {mrr_bruteforce_cosinesimilarity:.4f}")
    if all or pca:
        print(f"{DATASET_LABEL} MRR@100 for {'cosine-similarity' if NORMALIZED_EMBEDDINGS else 'dot-product'} search ({EMBEDDING_MODEL_LABEL}, {PCA_MRL_DIMENSION}-{'PCA-reduced' if PCA_REDUCTION else 'MRL-truncated'}): {mrr_bruteforce_pca:.4f}")
    if all or pca_and_quant:
        print(f"{DATASET_LABEL} MRR@100 for {'cosine-similarity' if NORMALIZED_EMBEDDINGS else 'dot-product'} search ({EMBEDDING_MODEL_LABEL}, {PCA_MRL_DIMENSION}-{'PCA-reduced' if PCA_REDUCTION else 'MRL-truncated'}, embedding {EMBEDDING_PRECISION} bits): {mrr_bruteforce_pca_quantized:.4f}")
    if all or clustering:
        print(f"{DATASET_LABEL} MRR@100 for {'cosine-similarity' if NORMALIZED_EMBEDDINGS else 'dot-product'} search ({EMBEDDING_MODEL_LABEL}, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {cluster_size_clustering} cluster elements, {DATASET_NUM_DOCS/NUM_CLUSTERS} average cluster element, {distortion_minilm_dotproduct_clustering:.1f}-avg-size-waste): {mrr_clustering_dotproduct:.4f}")
    if all or clustering_and_pca:
        print(f"{DATASET_LABEL} MRR@100 for {'cosine-similarity' if NORMALIZED_EMBEDDINGS else 'dot-product'} search ({EMBEDDING_MODEL_LABEL}, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {cluster_size_clustering_pca} cluster elements, {DATASET_NUM_DOCS/NUM_CLUSTERS} average cluster element, {distortion_minilm_dotproduct_clustering_pca:.1f}-avg-size-waste, {PCA_MRL_DIMENSION}-{'PCA-reduced' if PCA_REDUCTION else 'MRL-truncated'}): {mrr_clustering_pca:.4f}")
    if all or clustering_and_pca_and_quant:
        print(f"{DATASET_LABEL} MRR@100 for {'cosine-similarity' if NORMALIZED_EMBEDDINGS else 'dot-product'} search ({EMBEDDING_MODEL_LABEL}, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {cluster_size_clustering_pca_quantized} cluster elements, {DATASET_NUM_DOCS/NUM_CLUSTERS} average cluster element, {distortion_minilm_dotproduct_clustering_pca_quantized:.1f}-avg-size-waste, {PCA_MRL_DIMENSION}-{'PCA-reduced' if PCA_REDUCTION else 'MRL-truncated'}, embedding {EMBEDDING_PRECISION} bits): {mrr_clustering_pca_quantized:.4f}")

    """
    msmarc_mrr_distilbert_dotproduct = evaluate_mrr_for_bruteforce(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=768,
        cosine_similarity=False
    )

    msmarc_mrr_distilbert_cosinesimilarity = evaluate_mrr_for_bruteforce(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=768
    )
    msmarc_mrr_distilbert_cosinesimilarity_pca = evaluate_mrr_for_pca(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=192,
        cosine_similarity=False
    )

    msmarc_mrr_distilbert_cosinesimilarity_pca_quantized = evaluate_mrr_for_pca_and_quantization(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=192,
        cosine_similarity=False
    )

    msmarc_mrr_distilbert_dotproduct_clustering, msmarc_distortion_distilbert_dotproduct_clustering = evaluate_mrr_for_bruteforce_clustering(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=768,
        cosine_similarity=False
    )

    msmarc_mrr_distilbert_dotproduct_clustering_pca, msmarc_distortion_distilbert_dotproduct_clustering_pca = evaluate_mrr_for_clustering_and_pca_old(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=192,
        cosine_similarity=False
    )

    msmarc_mrr_distilbert_dotproduct_clustering_pca_quantized, msmarc_distortion_distilbert_dotproduct_clustering_pca_quantized = evaluate_mrr_for_clustering_and_pca_and_quantization(
        question_to_answers,
        model_label="distilbert",
        emb_dimension=192,
        cosine_similarity=False
    )
    print(f"{DATASET_LABEL} MRR@100 for dot-product search (distilbert): {msmarc_mrr_distilbert_dotproduct:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for cosine-similarity search (distilbert): {msmarc_mrr_distilbert_cosinesimilarity:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for cosine-similarity search (distilbert, pca-{PCA_DIMENSION} reduced): {msmarc_mrr_distilbert_cosinesimilarity_pca:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for cosine-similarity search (distilbert, pca-{PCA_DIMENSION} reduced, embedding {EMBEDDING_PRECISION} bits): {msmarc_mrr_distilbert_cosinesimilarity_pca_quantized:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for dot-product search (distilbert, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {msmarc_distortion_distilbert_dotproduct_clustering:.1f}-avg-size-waste): {msmarc_mrr_distilbert_dotproduct_clustering:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for dot-product search (distilbert, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {msmarc_distortion_distilbert_dotproduct_clustering_pca:.1f}-avg-size-waste, pca-{PCA_DIMENSION} reduced): {msmarc_mrr_distilbert_dotproduct_clustering_pca:.4f}")
    print(
        f"{DATASET_LABEL} MRR@100 for dot-product search (distilbert, sup{NUM_CLUSTERS}-sub{NUM_FINE_CLUSTERS}-multi{DOUBLE_ASSIGNMENT_PERCENT}-clustering, {msmarc_distortion_distilbert_dotproduct_clustering_pca_quantized:.1f}-avg-size-waste, pca-{PCA_DIMENSION}-reduced, embedding {EMBEDDING_PRECISION} bits): {msmarc_mrr_distilbert_dotproduct_clustering_pca_quantized:.4f}")
    """


def main():
    choices = list(inspect.signature(benchmark_all).parameters.keys())

    parser = argparse.ArgumentParser(description="Run benchmarks.")
    parser.add_argument(
        "modes",
        nargs="+",  # one or more values required
        choices=choices,
        help="Which benchmark mode(s) to run.",
    )
    args = parser.parse_args()

    kwargs = {choice: False for choice in choices}
    for mode in args.modes:
        kwargs[mode] = True

    benchmark_all(**kwargs)


if __name__ == "__main__":
    main()


"""
Functions to do individual search queries
"""
def search_over_all():
    search_text = "Is Emma a nice name?"

    # create embedding vector
    print("Encoding query...")
    query_vector = encode_query(search_text)

    # multiply with all embeddings
    print("Loading embeddings memmap...")
    embeddings = np.memmap(
        EMBEDDING_OUTPUT_DIR + "/all_embeddings_stacked.dat",
        dtype="float32",
        mode="r",
        shape=(DATASET_NUM_DOCS, EMBEDDING_DIMENSION)
    )
    scores = embeddings @ query_vector

    # get top 100 results
    print("Selecting top 100...")
    top_k = 100
    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    sentence_ids = np.load(
        EMBEDDING_OUTPUT_DIR + "/all_sentence_ids_stacked.npy",
        allow_pickle=True
    )

    sentences = np.load(
        EMBEDDING_OUTPUT_DIR + "/all_sentences_stacked.npy",
        allow_pickle=True
    )

    print("\nTop 100 Results:\n")

    for rank, idx in enumerate(top_indices):
        print(f"Rank {rank + 1}")
        print(f"Score: {scores[idx]:.4f}")
        print(f"SentenceID: {sentence_ids[idx]}")
        print(f"Sentence: {sentences[idx]}")
        print("-" * 80)
        if rank  ==  9 : break

