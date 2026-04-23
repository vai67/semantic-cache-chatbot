import json
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Cosine similarity threshold used to decide whether a cached response
# is semantically close enough to reuse.
# This value was selected empirically using an offline evaluation set.
SIMILARITY_THRESHOLD = 0.74

# Lower-bound guardrail for obviously unrelated matches.
# If the highest similarity score is still below this value, the query is
# treated as a clear cache miss rather than forcing a weak top match.
MIN_MEANINGFUL_SCORE = 0.30

# File used to persist cached entries between CLI sessions.
CACHE_FILE = "cache.json"


def preprocess_text(text):
    """
    Normalize query text before embedding.

    This lightweight preprocessing reduces superficial variation, such as
    capitalization and repeated whitespace, while preserving the query's
    semantic meaning.
    """
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def should_cache_response(response):
    """
    Determine whether a generated response is suitable for caching.

    The cache excludes generic fallback responses that are unlikely to be
    useful for future reuse.
    """
    lowered = response.lower()

    bad_patterns = [
        "as an ai, i cannot",
        "i am not able to help with that",
        "i don't have access to real-time",
    ]

    for pattern in bad_patterns:
        if pattern in lowered:
            return False

    return True


class SemanticCache:
    """
    Lightweight semantic cache for query/response reuse.

    Each cache entry stores:
    - original user query
    - generated response
    - normalized embedding vector
    - optional context hash for lightweight conversation scoping
    """

    def __init__(self):
        print("Loading embedding model...")

        # all-MiniLM-L6-v2 was chosen because it is lightweight, fast for
        # local inference, and effective for semantic similarity in a CLI setting.
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.entries = []

        # Session-level metrics
        self.total_lookups = 0
        self.total_hits = 0
        self.tokens_saved = 0

        self._load_from_disk()

    def _load_from_disk(self):
        """
        Load cached entries from disk if a cache file exists.

        Embeddings are stored as JSON lists and converted back to NumPy arrays
        after deserialization.
        """
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            for entry in data:
                entry["embedding"] = np.array(entry["embedding"], dtype=np.float32)

            self.entries = data
            print(f"Loaded {len(self.entries)} cached entries from disk.")
        else:
            print("No cache file found. Starting fresh.")

    def _estimate_tokens(self, text):
        """
        Estimate token usage for reporting purposes.

        This is a rough heuristic based on word count and is intended only
        for approximate savings metrics.
        """
        words = len(text.split())
        return int(words * 1.3)

    def lookup(self, query, context_hash=""):
        """
        Look up the most semantically similar cached query.

        Returns the cached response if:
        1. the best similarity score exceeds the reuse threshold, and
        2. the cached entry matches the provided context hash.

        Returns None when no suitable cached response is found.
        """
        self.total_lookups += 1

        if not self.entries:
            return None

        clean_query = preprocess_text(query)

        # Embeddings are normalized so cosine similarity comparisons are
        # consistent across queries.
        query_embedding = self.model.encode(
            [clean_query],
            normalize_embeddings=True
        )

        stored_embeddings = np.array(
            [entry["embedding"] for entry in self.entries],
            dtype=np.float32
        )

        scores = cosine_similarity(query_embedding, stored_embeddings)[0]

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_entry = self.entries[best_idx]

        print(f"[DEBUG] Best similarity score: {best_score:.4f}")
        print(f"[DEBUG] Best matched query: {best_entry['query']}")

        # Extremely low similarity indicates there is no meaningful match,
        # even if a highest-scoring entry technically exists.
        if best_score < MIN_MEANINGFUL_SCORE:
            print("[DEBUG] No meaningful semantic match found.")
            return None

        # Reuse the cached response only when both semantic similarity and
        # conversational context are aligned.
        if best_score >= SIMILARITY_THRESHOLD:
            if best_entry.get("context_hash", "") == context_hash:
                self.total_hits += 1
                self.tokens_saved += self._estimate_tokens(best_entry["response"])
                return best_entry["response"]

        return None

    def store(self, query, response, context_hash=""):
        """
        Store a new query/response pair in the cache.

        Responses that are too generic or fallback-like are intentionally
        excluded to keep the cache higher quality.
        """
        if not should_cache_response(response):
            print("[DEBUG] Response not cached because it was too generic.")
            return

        clean_query = preprocess_text(query)

        embedding = self.model.encode(
            [clean_query],
            normalize_embeddings=True
        )[0]

        self.entries.append({
            "query": query,
            "response": response,
            "embedding": embedding,
            "context_hash": context_hash
        })

    def save_to_disk(self):
        """
        Persist cache entries to disk as JSON.

        NumPy arrays are converted to Python lists before serialization.
        """
        data = []

        for entry in self.entries:
            data.append({
                "query": entry["query"],
                "response": entry["response"],
                "embedding": entry["embedding"].tolist(),
                "context_hash": entry["context_hash"]
            })

        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_stats(self):
        """
        Return session-level cache metrics for CLI reporting.
        """
        if self.total_lookups > 0:
            hit_rate = (self.total_hits / self.total_lookups) * 100
        else:
            hit_rate = 0

        return {
            "total_queries": self.total_lookups,
            "cache_hits": self.total_hits,
            "hit_rate": round(hit_rate, 1),
            "tokens_saved": self.tokens_saved
        }