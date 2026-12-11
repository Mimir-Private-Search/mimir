"""
parameters.py

This file sets **all** parameters for the MRR evaluation pipeline.
To calculate the MRR for certain embedding values, just change those parameters in this file here.

If you want to sweep over different values, define those lists of values in search_quality_parameters.py.
This allows you to sweep over either the number of clusters (NUM_CLUSTERS), the embedding length (PCA_MRL_DIMENSION) or
the embedding precision (EMBEDDING_PRECISION). During teh sweep all other parameters are taken from this file.

If you want to run Mimir's evaluation for this parameters, run local_orchestrator.py, but better read the README first.
"""

# I tried the datasets WikiQA and MSMARCO
#DATASET_FILE = "../documents_dataset/WikiQA_corpus.tsv"
#DATASET_QA_FILE = "../documents_dataset/WikiQASent.pos.ans.tsv"
#DATASET_LABEL = "WikiQA"
#DATASET_NUM_DOCS = 29208
DATASET_FILE = "documents_dataset/msmarco-docs-dummy-set-5000+100.tsv"  # MSMARCO dataset file should be downloaded and saved as "documents_dataset/msmarco-doc.tsv"
DATASET_QUERIES_FILE = "documents_dataset/msmarco-docdev-queries.tsv"
DATASET_ANSWERS_FILE = "documents_dataset/msmarco-docdev-qrels.tsv"
DATASET_LABEL = "MSMarco"
DATASET_NUM_DOCS = 5100  # MSMARCO dataset size: 3213835
SHARD_OUTPUT_DIR = f"documents_dataset/{DATASET_LABEL}_shards"


# I tried different models:
#EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
#EMBEDDING_MODEL_LABEL = "minilm"
#EMBEDDING_DIMENSION = 384  # given by model
#EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
#EMBEDDING_MODEL_LABEL = "bge"
#EMBEDDING_DIMENSION = 384  # given by model
EMBEDDING_MODEL = "sentence-transformers/msmarco-distilbert-base-tas-b"
EMBEDDING_MODEL_LABEL = "distilbert"  # this is just for the directory and file names
EMBEDDING_DIMENSION = 768  # given by model
EMBEDDING_OUTPUT_DIR = f"documents_dataset/{DATASET_LABEL}_embeddings_{EMBEDDING_MODEL_LABEL}"
NORMALIZED_EMBEDDINGS = False  # distilbert is trained for dot-product similarity, this is False; for it best is set to True

# sorry for the misleading variable name. The embedding generation was never distributet over multiple machines, but the workload is batched into this number of batches(/shards). Each batch's results are saved in it's own file. After all batches were processed they are stacked into one numpy .dat matrix dump.
NUM_VMs = 10   # number of worker machines; for MS MARCO set to 1000
NUM_SHARDS = NUM_VMs   # number of shards to split dataset
DEVICE = "cpu"  # "cuda" for GPU usage on server

# clustering
NUM_CLUSTERS = 2  # The number of clusters dependent on the instatiation of Mimir, i.e. 1280 or 45
NUM_FINE_CLUSTERS = 40  # This is NOT used for Mimir, but needs to be set to a higher value than NUM_CLUSTERS for the pipeline to works; this is used if CLUSTER_WITH_SUBCLUSTERS or CLUSTER_WITH_SUBCLUSTERS_AND splitting is used.
assert(DATASET_NUM_DOCS / NUM_CLUSTERS >= 100)
CLUSTER_WITH_SUBCLUSTERS = False  # NOT used for Mimir
CLUSTER_WITH_SUBCLUSTERS_AND_SPLITTING = False  # NOT used for Mimir
CLUSTER_WITH_SPLITTING = True  # used for Mimir
assert(sum([CLUSTER_WITH_SUBCLUSTERS, CLUSTER_WITH_SUBCLUSTERS_AND_SPLITTING, CLUSTER_WITH_SPLITTING]) == 1)  # decide between the three modes
KMEANS_N_ITER = 10  # Mimir uses 50
KMEANS_N_REDO = 3  # Mimir uses 3
DOUBLE_ASSIGNMENT_PERCENT = 0  # give in percent; Mimir uses 0
CLUSTERS_OUTPUT_DIR = f"documents_dataset/{DATASET_LABEL}_clusters_{EMBEDDING_MODEL_LABEL}_SUPC{NUM_CLUSTERS}_SUBC{NUM_FINE_CLUSTERS}_DOUBLEASSIGN{DOUBLE_ASSIGNMENT_PERCENT}"

# dimension reduction
PCA_REDUCTION = True  # used for Mimir
MRL_TRUNCATION = False  # NOT used for Mimir
assert(PCA_REDUCTION != MRL_TRUNCATION) # decide between the two modes
PCA_MRL_DIMENSION = 192  # embedding length after PCA reduction, i.e. 192

# float-to-integer quantization
EMBEDDING_PRECISION = 5  # number of precision bits, i.e 5 or 4
SMALLEST_EMBEDDING_ELEMENT_VALUE = -2**(EMBEDDING_PRECISION-1)
LARGEST_EMBEDDING_ELEMENT_VALUE = 2**(EMBEDDING_PRECISION-1)-1

NUM_BENCHMARK_QUERIES = 100  # Mimir's evaluation uses 1000; there are at most 5185 queries in the dataset
QUALITY_BENCHMARK_DIR = f"search_quality_results/{DATASET_LABEL}_{EMBEDDING_MODEL_LABEL}/{DATASET_NUM_DOCS}docs_{NUM_BENCHMARK_QUERIES}ques"

CPP_DB_FILES_DIR = f"cpp_database_files/{DATASET_LABEL}_{EMBEDDING_MODEL_LABEL}_{DATASET_NUM_DOCS}docs_{PCA_MRL_DIMENSION}PCA_{EMBEDDING_PRECISION}bits_{NUM_CLUSTERS}clusters"
