"""
Configuration constants for the semantic search system.
All tunable parameters are centralised here for easy experimentation.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_PERSIST_DIR = os.path.join(DATA_DIR, "chroma_db")
CLUSTERING_MODEL_DIR = os.path.join(DATA_DIR, "clustering")

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
# all-MiniLM-L6-v2: 384-dim, fast inference, strong STS benchmark scores.
# Chosen over larger models (e.g. all-mpnet-base-v2, 768-dim) because this
# system needs low-latency query embedding and the smaller vectors also
# reduce storage and clustering compute costs.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
COLLECTION_NAME = "newsgroups"

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
# PCA dimensionality before GMM — avoids ill-conditioned covariance matrices
# while retaining most variance.  50 dims is a common sweet-spot for hundreds
# of thousands of vectors in 384-dim space.
PCA_COMPONENTS = 50
CLUSTER_RANGE = range(10, 36, 5)          # k values to sweep: 10,15,20,25,30,35
GMM_COVARIANCE_TYPE = "full"              # "full" captures correlations across dims
GMM_MAX_ITER = 300
GMM_N_INIT = 3                            # number of GMM initialisations

# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------
# The similarity threshold is THE central tunable.
# • 0.95  → almost-exact paraphrase only → very few hits, very safe
# • 0.85  → semantically equivalent queries → good hit-rate, high quality
# • 0.70  → loosely related queries → high hit-rate, quality degrades
# Default 0.85 balances hit-rate with result relevance.
CACHE_SIMILARITY_THRESHOLD = 0.85

# Number of top clusters to search during cache lookup.
# Searching only the top-2 clusters makes lookup O(n/k) instead of O(n).
CACHE_TOP_K_CLUSTERS = 2

# Maximum cache entries before LRU eviction kicks in.
CACHE_MAX_ENTRIES = 10_000

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
SEARCH_TOP_K = 5  # number of documents to return per query
