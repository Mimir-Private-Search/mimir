from db_fingerprints.clustering import cluster
from db_fingerprints.embedding import create_embeddings

dataset_file = "../dataset.csv"

# create embeddings
document_embeddings = create_embeddings(dataset_file)

# cluster embeddings
cluster(document_embeddings)


# create embedding database

# create document database
