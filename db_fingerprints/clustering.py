import numpy as np
import pandas as pd
import joblib
from sklearn.mixture import GaussianMixture
import skfuzzy as fuzz
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from utils import load_data_from_csv

def cluster(embeddings, n_clusters=4, pca_dimensions=2):
    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embeddings)
    joblib.dump(pca, f"pca_{pca_dimensions}.joblib")

    # load again pca:
    #pca = joblib.load(f"pca_{pca_dimensions}.joblib")
    #pca.transform(query)

    tsne = TSNE(n_components=2, perplexity=30)
    reduced_embeddings = tsne.fit_transform(embeddings)

    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.6)
    plt.title("Embeddings (PCA projection)")
    plt.show()

    sentences = load_data_from_csv("../dataset.csv")

    if len(sentences) != len(reduced_embeddings):
        raise ValueError("Mismatch: number of sentences and embeddings differ")

    # ============================================================
    # 🌀 Fuzzy C-Means
    # ============================================================
    data_T = reduced_embeddings.T

    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        data_T,
        c=n_clusters,
        m=2.0,
        error=0.005,
        maxiter=1000,
        init=None
    )

    u_T = u.T
    # TODO change this such that relative threshold is relative to num clusters, and not to confidence value
    relative_threshold = 0.7
    fcm_multi_assignments = []
    for i, memberships in enumerate(u_T):
        max_val = np.max(memberships)
        assigned_clusters = np.where(memberships >= relative_threshold * max_val)[0].tolist()
        fcm_multi_assignments.append(assigned_clusters)
        print(f"Sample {i}: memberships = {np.round(memberships, 3)}, assigned to clusters = {assigned_clusters}")


    fcm_results = pd.DataFrame({
        "Index": np.arange(len(reduced_embeddings)),
        "Sentence": sentences,
        "Cluster": fcm_multi_assignments
    })

    print("\n=== Fuzzy C-Means Clusters ===")
    for cluster_id in range(n_clusters):
        cluster_sentences = fcm_results[
            fcm_results["Cluster"].apply(lambda x: cluster_id in x)
        ]["Sentence"].tolist()
        print(f"\nCluster {cluster_id}:")
        for s in cluster_sentences:
            print(f" - {s}")

    # ============================================================
    # 🎯 Gaussian Mixture Model
    # ============================================================
    gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=42)
    gmm.fit(reduced_embeddings)

    gmm_labels = gmm.predict(reduced_embeddings)
    gmm_results = pd.DataFrame({
        "Index": np.arange(len(reduced_embeddings)),
        "Sentence": sentences,
        "Cluster": gmm_labels
    })

    print("\n=== Gaussian Mixture Model Clusters ===")
    for cluster_id in range(n_clusters):
        cluster_sentences = gmm_results[gmm_results["Cluster"] == cluster_id]["Sentence"].tolist()
        print(f"\nCluster {cluster_id}:")
        for s in cluster_sentences:
            print(f" - {s}")

    # ============================================================
    # 🔍 Comparison
    # ============================================================
    comparison = pd.DataFrame({
        "Index": np.arange(len(reduced_embeddings)),
        "Sentence": sentences,
        "FCM_Cluster": fcm_multi_assignments,
        "GMM_Cluster": gmm_labels
    })

    print("\n=== Comparison FCM vs GMM ===")
    print(comparison.head(10))
