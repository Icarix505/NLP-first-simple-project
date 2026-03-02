import pandas as pd

file=pd.read_csv("reviews_places_merged.csv", low_memory=False)
print(file.columns.tolist())
print(file.shape)

print(file.isna().sum())

df = pd.read_csv("reviews_places_merged.csv", low_memory=False)
#part 1 preprocessing
# Keep only English reviews

df = df[df["langue"] == "en"].copy()

# Keep the 2 columns we truly need for the model
df = df[["idplace", "review", "typeR",
         "restaurant_type_names_str", "cuisine_names_str",
         "attraction_subcategorie_names_str", "attraction_subtype_names_str"
        ]].copy()

# Clean missing text
df["review"] = df["review"].fillna("").astype(str)

# reduce discrepancy (cap number of reviews per place)
MAX_REVIEWS_PER_PLACE = 50
df["rank"] = df.groupby("idplace").cumcount()
df = df[df["rank"] < MAX_REVIEWS_PER_PLACE].drop(columns=["rank"])

# Aggregate reviews -> 1 big text per place
places = df.groupby("idplace").agg(
    document=("review", lambda s: " ".join(s.tolist())),
    typeR=("typeR", "first"),
    restaurant_type_names_str=("restaurant_type_names_str", "first"),
    cuisine_names_str=("cuisine_names_str", "first"),
    attraction_subcategorie_names_str=("attraction_subcategorie_names_str", "first"),
    attraction_subtype_names_str=("attraction_subtype_names_str", "first"),
).reset_index()
#important for sbert. SBERT has max input length. If your document is huge, the end is ignored.
MAX_WORDS_DOC = 800
places["document"] = places["document"].astype(str).str.split().apply(lambda w: " ".join(w[:MAX_WORDS_DOC]))

print("Places:", places.shape)
print(places.head())
df = df[df["review"].str.len() >= 30].copy()

#part 1.1
import numpy as np

rng = np.random.RandomState(42)
idx = np.arange(len(places))
rng.shuffle(idx)

half = len(idx) // 2
train_idx = idx[:half]
test_idx  = idx[half:]

train_places = places.iloc[train_idx].reset_index(drop=True)
test_places  = places.iloc[test_idx].reset_index(drop=True)

print("Train places:", train_places.shape)
print("Test places :", test_places.shape)

from rank_bm25 import BM25Okapi

# very simple tokenization
test_tokens  = [txt.lower().split() for txt in test_places["document"].tolist()]
bm25 = BM25Okapi(test_tokens)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# Encode ONLY the place documents (reviews text)
test_emb = model.encode(test_places["document"].tolist(), show_progress_bar=True, normalize_embeddings=True)


def to_set(x):
    if pd.isna(x):
        return set()
    # assumes "a, b, c" format
    return set([t.strip().lower() for t in str(x).split(",") if t.strip()])

def match_level1(q, c):
    return q["typeR"] == c["typeR"]

def match_level2(q, c):
    # must be same type first (otherwise meaningless)
    if q["typeR"] != c["typeR"]:
        return False

    t = q["typeR"]

    if t == "R":  # Restaurant
        qA = to_set(q["restaurant_type_names_str"]) | to_set(q["cuisine_names_str"])
        cA = to_set(c["restaurant_type_names_str"]) | to_set(c["cuisine_names_str"])
        return len(qA.intersection(cA)) > 0

    if t == "A" or t == "AP":  # Attraction / Attraction Product
        qA = to_set(q["attraction_subcategorie_names_str"]) | to_set(q["attraction_subtype_names_str"])
        cA = to_set(c["attraction_subcategorie_names_str"]) | to_set(c["attraction_subtype_names_str"])
        return len(qA.intersection(cA)) > 0

    if t == "H":  # Hotel
        # If you have priceRange in your file, add it here.
        # Fallback: just type match
        return True

    return False

def ranking_error(query_row, ranked_test_indices, level=1):
    # find the first candidate that matches metadata
    for pos, j in enumerate(ranked_test_indices):
        cand = test_places.iloc[j]
        if level == 1 and match_level1(query_row, cand):
            return pos
        if level == 2 and match_level2(query_row, cand):
            return pos
# Paths
    return None  # undefined -> not tested

sbert_err1 = []
sbert_err2 = []

# encode queries
train_emb = model.encode(train_places["document"].tolist(), show_progress_bar=True, normalize_embeddings=True)


from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")  # strong + lightweight
K = 20

q = train_places.iloc[0]
q_emb = train_emb[0]
sims = (test_emb @ q_emb)
topk_idx = np.argsort(sims)[::-1][:K]

pairs = [(q["document"], test_places.iloc[j]["document"]) for j in topk_idx]
ce_scores = reranker.predict(pairs)

reranked_topk = topk_idx[np.argsort(ce_scores)[::-1]]




ce_err1, ce_err2 = [], []

for i in range(len(train_places)):
    q = train_places.iloc[i]

    #  SBERT retrieves top-K
    sims = (test_emb @ train_emb[i])
    topk_idx = np.argsort(sims)[::-1][:K]

    #  Cross-Encoder reranks top-K
    pairs = [(q["document"], test_places.iloc[j]["document"]) for j in topk_idx]
    ce_scores = reranker.predict(pairs)  # score each (query, candidate)

    reranked_topk = topk_idx[np.argsort(ce_scores)[::-1]]  # best first

    # Evaluate ranking error on reranked list
    e1 = ranking_error(q, reranked_topk, level=1)
    e2 = ranking_error(q, reranked_topk, level=2)

    if e1 is not None: ce_err1.append(e1)
    if e2 is not None: ce_err2.append(e2)

print("Cross-Encoder (SBERT->CE) Level1 mean error:", np.mean(ce_err1), "tested:", len(ce_err1))
print("Cross-Encoder (SBERT->CE) Level2 mean error:", np.mean(ce_err2), "tested:", len(ce_err2))


bm25_err1 = []
bm25_err2 = []

for _, q in train_places.iterrows():
    q_tokens = q["document"].lower().split()

    scores = bm25.get_scores(q_tokens)          # BM25 score for each test place
    ranked = np.argsort(scores)[::-1]           # indices sorted best -> worst

    e1 = ranking_error(q, ranked, level=1)
    e2 = ranking_error(q, ranked, level=2)

    if e1 is not None: bm25_err1.append(e1)
    if e2 is not None: bm25_err2.append(e2)

print("BM25 Level1 mean error:", np.mean(bm25_err1), "tested:", len(bm25_err1))
print("BM25 Level2 mean error:", np.mean(bm25_err2), "tested:", len(bm25_err2))

# comparison separator removed
print(f"Level1 mean error: BM25={np.mean(bm25_err1):.3f} | SBERT={np.mean(sbert_err1):.3f}")
print(f"Level2 mean error: BM25={np.mean(bm25_err2):.3f} | SBERT={np.mean(sbert_err2):.3f}")