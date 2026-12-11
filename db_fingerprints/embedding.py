from sentence_transformers import SentenceTransformer, util
from utils import load_data_from_csv


def create_embeddings(dataset_file):

    # load data
    data_set = load_data_from_csv(dataset_file)
    print(data_set)

    # create fingerprint for each file
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    embeddings = model.encode(data_set)
    return embeddings


def query_dataset(query_string, embedding_matrix):
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    query_embeddings = model.encode([query_string])

    similarity_matrix = embedding_matrix @ query_embeddings.T
    print("Cosine similarity matrix:")
    print(similarity_matrix)


embedding_matrix = create_embeddings("../dataset.csv")

query = "Costs of a pet"

query_dataset(query, embedding_matrix)
