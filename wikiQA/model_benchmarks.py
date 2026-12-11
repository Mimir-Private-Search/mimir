"""
MS MARCO Embedding Benchmark
Evaluates multiple sentence-transformer models using MRR@10
with both dot-product and cosine similarity on the first 100 queries.

Data is loaded from local TSV files:
  DATASET_FILE        – doc_id \t url \t title \t body
  DATASET_QUERIES_FILE – query_id \t query_text
  DATASET_ANSWERS_FILE – query_id \t 0 \t doc_id \t 1   (qrels)
"""
import csv
import sys

csv.field_size_limit(sys.maxsize)

import time
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

# ── Config ────────────────────────────────────────────────────────────────────

# DATASET_FILE         = "documents_dataset/msmarco-docs-dummy-set-100+50.tsv"
DATASET_FILE       = "documents_dataset/msmarco-docs-dummy-set-5000+100.tsv"
DATASET_QUERIES_FILE = "documents_dataset/msmarco-docdev-queries.tsv"
DATASET_ANSWERS_FILE = "documents_dataset/msmarco-docdev-qrels.tsv"

MODELS = [
    "BAAI/bge-small-en-v1.5",
    #"intfloat/e5-large-v2",
    #"sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/msmarco-distilbert-base-tas-b",
]

# Models that support Matryoshka (MRL) — will be evaluated at both full and
# MRL_DIM dimensions. Add any MRL-capable model name here.
MRL_MODELS = {
    "nomic-ai/nomic-embed-text-v1.5",
    "mixedbread-ai/mxbai-embed-large-v1",
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/msmarco-distilbert-base-tas-b",
    "sentence-transformers/all-MiniLM-L6-v2",
}

# The truncated embedding length to test for MRL models
MRL_DIM = 128

# Some models need a task prefix for queries / passages
QUERY_PREFIX = {
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-large-v2": "query: ",
}
PASSAGE_PREFIX = {
    "intfloat/e5-large-v2": "passage: ",
}

NUM_QUERIES = 100
MRR_K = 100

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_max_seq_length(model_name: str) -> int:
    """Return the model's maximum token length from its tokenizer config."""
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        return tok.model_max_length
    except Exception:
        return -1


def mrr_at_k(ranks: list[int], k: int = 100) -> float:
    """Mean Reciprocal Rank @ k.  `ranks` is 1-based position of correct answer."""
    scores = [1.0 / r if r <= k else 0.0 for r in ranks]
    return float(np.mean(scores))


def similarity_dot(query_embs: np.ndarray, passage_embs: np.ndarray) -> np.ndarray:
    #return query_embs @ passage_embs.T
    return np.array([passage_embs @ q for q in query_embs])


def similarity_cosine(query_embs: np.ndarray, passage_embs: np.ndarray) -> np.ndarray:
    q = query_embs / (np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-9)
    p = passage_embs / (np.linalg.norm(passage_embs, axis=1, keepdims=True) + 1e-9)
    return q @ p.T


# How many top retrieved docs to print per query (set to 0 to disable)
DEBUG_TOP_K = 5
# Print full sorted scores for this specific query ID (set to None to disable)
DEBUG_QUERY_ID = "14151"

def evaluate(q_embs, p_embs, correct_doc_indices, mrr_k,
             query_ids=None, queries_text=None, correct_doc_ids=None,
             doc_ids=None, doc_texts=None):
    """Run both similarity metrics and return a list of (sim_name, mrr) tuples."""
    out = []
    for sim_name, sim_fn in [("dot-product", similarity_dot),
                              ("cosine",      similarity_cosine)]:
        #print(f"q_embs_0: {q_embs[1]}")
        #print("norm q_embs:", np.linalg.norm(q_embs[1]))
        #print(f"p_embs_0: {p_embs[1]}")
        #print("norm p_embs_0:", [np.linalg.norm(p_embs[i]) for i in range(len(p_embs))])
        scores = sim_fn(q_embs, p_embs)
        top_indices = np.argpartition(scores[1], -100)[-100:]
        #print(f"top 100 scores: {scores[1][top_indices]}")
        #print(f"top indices: {np.argsort(scores[1][top_indices])}")
        #print(f"top indices sorted: {top_indices[np.argsort(scores[1][top_indices])[::-1]]}")
        ranks = []
        print(f"\n  --- Per-query debug ({sim_name}) ---")
        for qi, correct_doc_idx in enumerate(correct_doc_indices):
            #if qi != 1:
            #    continue
            row = scores[qi]
            rank = int(np.sum(row >= row[correct_doc_idx]))  # 1-based, pessimistic ties

            print(f"inverse rank value: {mrr_at_k([rank], k=mrr_k)}")
            ranks.append(rank)

            qid   = query_ids[qi]        if query_ids   else str(qi)
            qtext = queries_text[qi][:70] if queries_text else ""
            cdid  = correct_doc_ids[qi]  if correct_doc_ids else str(correct_doc_idx)

            correct_score = row[correct_doc_idx]

            print(f"  [{qi:3d}] qid={qid} | query=\"{qtext}\"")
            print(f"         correct_doc={cdid} | correct_score={correct_score:.4f} | rank={rank}")

            if DEBUG_TOP_K > 0:
                # get top-DEBUG_TOP_K indices sorted by score descending
                top_k_indices = np.argpartition(row, -DEBUG_TOP_K)[-DEBUG_TOP_K:]
                top_k_indices = top_k_indices[np.argsort(row[top_k_indices])[::-1]]
                print(f"         top-{DEBUG_TOP_K} retrieved:")
                for r, idx in enumerate(top_k_indices):
                    did = doc_ids[idx] if doc_ids else str(idx)
                    marker = " ✓ CORRECT" if idx == correct_doc_idx else ""
                    print(f"           rank {r+1:2d}: doc={did}  score={row[idx]:.4f}{marker}")

            # ── Full score dump for the specific debug query ──────────────────
            if DEBUG_QUERY_ID is not None and qid == DEBUG_QUERY_ID:
                print(f"The query_embedding is {q_embs[qi]}")
                sorted_indices = np.argsort(row)[::-1]
                print(f"\n  ════ Full score dump for qid={qid} ({sim_name}) ════")
                print(f"  query: {queries_text[qi] if queries_text else ''}")
                print(f"  {'Rank':>5}  {'DocID':<15}  {'Score':>10}  {'Correct?'}")
                print(f"  {'-'*50}")
                for r, idx in enumerate(sorted_indices):
                    did = doc_ids[idx] if doc_ids else str(idx)
                    marker = "✓ CORRECT" if idx == correct_doc_idx else ""
                    print(f"  {r+1:>5}  {did:<15}  {row[idx]:>10.5f}  {marker}")
                print(f"  ════ end score dump ════\n")

        out.append((sim_name, mrr_at_k(ranks, k=mrr_k)))
    return out


# ── Data loading ──────────────────────────────────────────────────────────────

print("Loading documents …")
# Format: doc_id \t url \t title \t body
doc_id_to_text: dict[str, str] = {}
with open(DATASET_FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t", fieldnames=["doc_id", "url", "title", "body"])
    for row in reader:
        doc_id_to_text[row["doc_id"]] = row["body"].strip()

print(f"  Documents loaded: {len(doc_id_to_text)}")

print("Loading queries …")
# Format: query_id \t query_text  — take first NUM_QUERIES lines (same as your code)
all_queries: dict[str, str] = {}
with open(DATASET_QUERIES_FILE, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= NUM_QUERIES:
            break
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) < 2:
            continue
        all_queries[parts[0]] = parts[1]

print(f"  Queries loaded: {len(all_queries)}")

print("Loading qrels …")
# Format: query_id \t 0 \t doc_id \t 1
qrels: dict[str, str] = {}   # query_id → relevant doc_id
with open(DATASET_ANSWERS_FILE, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split()
        if len(parts) < 3:
            continue
        if parts[0] in all_queries:   # only keep qrels for our 100 queries
            qrels[parts[0]] = parts[2]

print(f"  Qrels loaded   : {len(qrels)}")

# ── Build evaluation set ──────────────────────────────────────────────────────

doc_ids   = list(doc_id_to_text.keys())
doc_texts = [doc_id_to_text[d] for d in doc_ids]
doc_index = {d: i for i, d in enumerate(doc_ids)}   # doc_id → position in list

queries_eval: list[str] = []
correct_doc_indices: list[int] = []
query_ids_eval: list[str] = []
correct_doc_ids_eval: list[str] = []

missing = []
for qid, qtext in all_queries.items():
    rel_doc = qrels.get(qid)
    if rel_doc is None:
        missing.append((qid, "no qrel found"))
        continue
    if rel_doc not in doc_index:
        missing.append((qid, f"doc {rel_doc} not in document file"))
        continue
    queries_eval.append(qtext)
    correct_doc_indices.append(doc_index[rel_doc])
    query_ids_eval.append(qid)
    correct_doc_ids_eval.append(rel_doc)

if missing:
    print(f"  ⚠  {len(missing)} queries skipped (answer doc missing):")
    for qid, reason in missing:
        print(f"       qid={qid}: {reason}")

print(f"\nEvaluation set: {len(queries_eval)} queries × {len(doc_texts)} documents")
print("\nQuery/answer pairs selected:")
for i, (qid, qtext, doc_id) in enumerate(zip(query_ids_eval, queries_eval, correct_doc_ids_eval)):
    print(f"  [{i:3d}] qid={qid}  doc={doc_id}  query={qtext[:70]}")
print()

if not queries_eval:
    raise RuntimeError(
        "No valid query/answer pairs found. "
        "Check that qrels doc-IDs overlap with the document TSV."
    )

# ── Benchmark loop ────────────────────────────────────────────────────────────

results = []

for model_name in MODELS:
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    max_tokens = get_max_seq_length(model_name)
    print(f"  Max token length : {max_tokens}")

    model = SentenceTransformer(model_name) ##, trust_remote_code=True)
    model.max_seq_length = 512

    q_prefix = QUERY_PREFIX.get(model_name, "")
    p_prefix = PASSAGE_PREFIX.get(model_name, "")

    prefixed_queries  = [q_prefix + q for q in queries_eval]
    prefixed_passages = [p_prefix + p for p in doc_texts]

    # ── Encode (once — reuse for both full and MRL evaluations) ──────────────
    t0 = time.perf_counter()

    q_embs = model.encode(prefixed_queries,  batch_size=1,
                          show_progress_bar=True, convert_to_numpy=True)
    p_embs = model.encode(prefixed_passages, batch_size=64,
                          show_progress_bar=True, convert_to_numpy=True)
    elapsed = time.perf_counter() - t0

    native_dim = q_embs.shape[1]
    print(f"  Embedding length : {native_dim}")
    print(f"  Encoding time    : {elapsed:.1f}s")

    # ── Evaluate at full dimension ────────────────────────────────────────────
    for sim_name, mrr in evaluate(q_embs, p_embs, correct_doc_indices, MRR_K,
                                       query_ids=query_ids_eval, queries_text=queries_eval,
                                       correct_doc_ids=correct_doc_ids_eval,
                                       doc_ids=doc_ids, doc_texts=doc_texts):
        print(f"  MRR@{MRR_K} ({sim_name:12s}) [{native_dim:4d}-dim]: {mrr:.4f}")
        results.append({
            "model":      model_name,
            "similarity": sim_name,
            "emb_dim":    native_dim,
            "mrl":        False,
            "mrr":        mrr,
            "time_s":     elapsed,
            "max_tokens": max_tokens,
        })

    # ── Evaluate at MRL_DIM (only for MRL-capable models) ────────────────────
    if model_name in MRL_MODELS:
        if MRL_DIM >= native_dim:
            print(f"  ⚠  MRL_DIM={MRL_DIM} ≥ native dim={native_dim}, skipping MRL eval.")
        else:
            # Truncate to first MRL_DIM dimensions — valid because MRL models
            # are trained so that any prefix of the embedding is meaningful.
            q_mrl = q_embs[:, :MRL_DIM]
            p_mrl = p_embs[:, :MRL_DIM]
            for sim_name, mrr in evaluate(q_mrl, p_mrl, correct_doc_indices, MRR_K,
                                               query_ids=query_ids_eval, queries_text=queries_eval,
                                               correct_doc_ids=correct_doc_ids_eval,
                                               doc_ids=doc_ids, doc_texts=doc_texts):
                print(f"  MRR@{MRR_K} ({sim_name:12s}) [{MRL_DIM:4d}-dim MRL]: {mrr:.4f}")
                results.append({
                    "model":      model_name,
                    "similarity": sim_name,
                    "emb_dim":    MRL_DIM,
                    "mrl":        True,
                    "mrr":        mrr,
                    "time_s":     elapsed,
                    "max_tokens": max_tokens,
                })

    del model   # free GPU / RAM before next model

# ── Summary table ─────────────────────────────────────────────────────────────

print(f"\n{'='*86}")
print(f"{'Model':<38} {'Sim':>13} {'Dim':>6} {'MRL':>4} {f'MRR@{MRR_K}':>8} {'Time(s)':>8} {'MaxTok':>7}")
print("-" * 86)
for r in results:
    short = r["model"].split("/")[-1]
    mrl_flag = "yes" if r["mrl"] else ""
    print(
        f"{short:<38} {r['similarity']:>13} {r['emb_dim']:>6} {mrl_flag:>4} "
        f"{r['mrr']:>8.4f} {r['time_s']:>8.1f} {r['max_tokens']:>7}"
    )