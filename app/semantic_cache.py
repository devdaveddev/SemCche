"""
Semantic cache — built entirely from first principles.

No Redis, Memcached, or any caching library.  The entire data structure and
lookup mechanism is implemented here.

Architecture
────────────
The cache is a dict mapping cluster_id → list of CacheEntry. When a query
arrives, we:
  1. Compute its embedding
  2. Find its top-k cluster candidates via the GMM
  3. Only search cache entries in those clusters (cluster-aware pruning)
  4. Compute cosine similarity against each candidate
  5. If the best similarity ≥ threshold → cache hit

This makes lookup O(n/k) instead of O(n), where k is the number of clusters.
The cluster structure from Part 2 is doing real work here: as the cache grows,
each lookup only touches ~1/k of the total entries.

The Tunable Decision: similarity_threshold
───────────────────────────────────────────
This is THE central parameter of the cache.  It determines what "close enough"
means for two queries to be considered equivalent.

  threshold = 0.95  →  Near-exact paraphrases only.
                       Very safe: almost no false positives.
                       Very few hits: the cache is nearly useless.

  threshold = 0.90  →  Close paraphrases and minor rephrasing.
                       Good precision, moderate recall.

  threshold = 0.85  →  Semantically equivalent queries.      ← DEFAULT
                       Strong hit-rate while maintaining quality.
                       "best GPU for gaming" ≈ "top graphics card for games"

  threshold = 0.80  →  Broadly similar topics.
                       More hits, but results start to blur.

  threshold = 0.70  →  Loosely related queries.
                       High hit-rate, but cache returns are often only
                       tangentially relevant.

The interesting insight: lowering the threshold doesn't just increase hit-rate —
it changes WHAT the cache is.  At 0.95, it's a deduplication engine.  At 0.85,
it's a semantic equivalence detector. At 0.70, it becomes a topic classifier.
Each value reveals a different aspect of the embedding space's geometry.
"""

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import (
    CACHE_MAX_ENTRIES,
    CACHE_SIMILARITY_THRESHOLD,
    CACHE_TOP_K_CLUSTERS,
)


@dataclass
class CacheEntry:
    """A single cached query and its result."""
    query_text: str
    query_embedding: np.ndarray     # unit-normalised, shape (dim,)
    result: Any                     # the search result to return
    dominant_cluster: int           # the primary cluster for this query
    timestamp: float = field(default_factory=time.time)


@dataclass
class CacheHitResult:
    """Returned on a cache hit."""
    matched_query: str
    similarity_score: float
    result: Any
    dominant_cluster: int


class SemanticCache:
    """
    Cluster-aware semantic cache with cosine similarity matching.

    Thread-safe: all mutations are protected by a reentrant lock so the
    FastAPI async endpoints can safely share a single cache instance.
    """

    def __init__(
        self,
        similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD,
        top_k_clusters: int = CACHE_TOP_K_CLUSTERS,
        max_entries: int = CACHE_MAX_ENTRIES,
    ):
        self.similarity_threshold = similarity_threshold
        self.top_k_clusters = top_k_clusters
        self.max_entries = max_entries

        # cluster_id → OrderedDict[query_text → CacheEntry]
        # OrderedDict gives us O(1) move-to-end for LRU behaviour.
        self._buckets: Dict[int, OrderedDict[str, CacheEntry]] = {}

        # Stats
        self._hit_count = 0
        self._miss_count = 0

        # Thread safety
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def lookup(
        self,
        query_embedding: np.ndarray,
        cluster_ids: List[int],
    ) -> Optional[CacheHitResult]:
        """
        Search the cache for a semantically similar query.

        Parameters
        ----------
        query_embedding : np.ndarray, shape (dim,)
            L2-normalised query embedding.
        cluster_ids : list[int]
            Top-k cluster IDs for this query (from the GMM).
            Only entries in these clusters are checked — this is the
            cluster-aware pruning that makes lookup O(n/k).

        Returns
        -------
        CacheHitResult if a match is found above the threshold, else None.
        """
        with self._lock:
            best_sim = -1.0
            best_entry: Optional[CacheEntry] = None

            for cid in cluster_ids:
                bucket = self._buckets.get(cid)
                if bucket is None:
                    continue

                for entry in bucket.values():
                    # Cosine similarity — since both vectors are unit-normalised,
                    # this is just the dot product.
                    sim = float(np.dot(query_embedding, entry.query_embedding))
                    if sim > best_sim:
                        best_sim = sim
                        best_entry = entry

            if best_entry is not None and best_sim >= self.similarity_threshold:
                self._hit_count += 1
                # LRU: move this entry to the end of its bucket
                cid = best_entry.dominant_cluster
                bucket = self._buckets[cid]
                bucket.move_to_end(best_entry.query_text)
                return CacheHitResult(
                    matched_query=best_entry.query_text,
                    similarity_score=round(best_sim, 4),
                    result=best_entry.result,
                    dominant_cluster=best_entry.dominant_cluster,
                )

            self._miss_count += 1
            return None

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def put(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        result: Any,
        dominant_cluster: int,
    ) -> None:
        """
        Add a new entry to the cache.

        If the cache exceeds max_entries, the least-recently-used entry
        (across all buckets) is evicted.
        """
        with self._lock:
            entry = CacheEntry(
                query_text=query_text,
                query_embedding=query_embedding,
                result=result,
                dominant_cluster=dominant_cluster,
            )

            cid = dominant_cluster
            if cid not in self._buckets:
                self._buckets[cid] = OrderedDict()

            self._buckets[cid][query_text] = entry

            # Evict if over capacity
            if self._total_entries() > self.max_entries:
                self._evict_lru()

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def _total_entries(self) -> int:
        return sum(len(b) for b in self._buckets.values())

    def _evict_lru(self) -> None:
        """Remove the oldest entry across all buckets."""
        oldest_time = float("inf")
        oldest_cid = None
        oldest_key = None

        for cid, bucket in self._buckets.items():
            if bucket:
                # First item in OrderedDict is the least-recently-used
                key = next(iter(bucket))
                entry = bucket[key]
                if entry.timestamp < oldest_time:
                    oldest_time = entry.timestamp
                    oldest_cid = cid
                    oldest_key = key

        if oldest_cid is not None and oldest_key is not None:
            del self._buckets[oldest_cid][oldest_key]

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Flush the entire cache and reset statistics."""
        with self._lock:
            self._buckets.clear()
            self._hit_count = 0
            self._miss_count = 0

    def stats(self) -> Dict[str, Any]:
        """Return current cache statistics."""
        with self._lock:
            total = self._total_entries()
            total_queries = self._hit_count + self._miss_count
            return {
                "total_entries": total,
                "hit_count": self._hit_count,
                "miss_count": self._miss_count,
                "hit_rate": round(self._hit_count / total_queries, 3) if total_queries > 0 else 0.0,
            }
