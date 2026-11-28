"""
memory_store.py
In-memory Qdrant collection with full reliability payload schema.
Handles: embed, upsert, retrieve (similarity-only and reliability-aware).
"""

import math
import time
import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Query,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

COLLECTION = "episodic_memory"
EMBED_DIM  = 384          # all-MiniLM-L6-v2
LAMBDA     = 0.01         # recency decay rate


class MemoryStore:
    """
    Wraps an in-memory Qdrant collection.
    Each memory point has:
      - vector: sentence-transformer embedding of the reflection
      - payload: full reliability schema (SR, confidence, recency_ts, etc.)
    """

    def __init__(self):
        self.client = QdrantClient(":memory:")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )

    # ------------------------------------------------------------------ #
    #  Write                                                               #
    # ------------------------------------------------------------------ #

    def add_memory(
        self,
        reflection: str,
        task_category: str,
        confidence: float,
    ) -> str:
        """
        Insert a brand-new memory with SR = 0 (never retrieved yet).
        Returns the generated memory ID.
        """
        mem_id = str(uuid.uuid4())
        vector = self.encoder.encode(reflection).tolist()
        payload = {
            "reflection":      reflection,
            "task_category":   task_category,
            "success_rate":    0.0,
            "times_retrieved": 0,
            "times_helpful":   0,
            "confidence":      float(confidence),
            "recency_ts":      int(time.time()),
            "memory_id":       mem_id,
        }
        self.client.upsert(
            collection_name=COLLECTION,
            points=[PointStruct(id=mem_id, vector=vector, payload=payload)],
        )
        return mem_id

    def update_sr(self, mem_id: str, was_helpful: bool):
        """
        After an episode ends, increment times_retrieved (and times_helpful
        if the task succeeded) for every memory that was retrieved this episode.
        Recomputes success_rate in place.
        """
        results = self.client.retrieve(
            collection_name=COLLECTION,
            ids=[mem_id],
            with_payload=True,
        )
        if not results:
            return
        payload = results[0].payload
        payload["times_retrieved"] += 1
        if was_helpful:
            payload["times_helpful"] += 1
        tr = payload["times_retrieved"]
        th = payload["times_helpful"]
        payload["success_rate"] = round(th / tr, 4) if tr > 0 else 0.0
        self.client.set_payload(
            collection_name=COLLECTION,
            payload=payload,
            points=[mem_id],
        )

    # ------------------------------------------------------------------ #
    #  Read                                                                #
    # ------------------------------------------------------------------ #

    def _recency_score(self, recency_ts: int) -> float:
        delta_days = (time.time() - recency_ts) / 86400.0
        return math.exp(-LAMBDA * delta_days)

    def retrieve_similarity_only(
        self,
        query: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """Baseline B: top-k by cosine similarity only."""
        vector = self.encoder.encode(query).tolist()
        qfilter = None
        if category_filter:
            qfilter = Filter(
                must=[FieldCondition(
                    key="task_category",
                    match=MatchValue(value=category_filter),
                )]
            )
        response = self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )
        results = []
        for h in response.points:
            p = h.payload
            p["_sim_score"] = round(h.score, 4)
            p["_final_score"] = round(h.score, 4)
            results.append(p)
        return results

    def retrieve_reliability_aware(
        self,
        query: str,
        top_k: int = 3,
        alpha: float = 0.4,
        beta:  float = 0.3,
        gamma: float = 0.2,
        delta: float = 0.1,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Our method: top-k by composite score (Equation 1).
        Score = alpha*sim + beta*SR + gamma*R + delta*C
        Fetches top 20 by similarity first, then re-ranks by composite score.
        """
        vector = self.encoder.encode(query).tolist()
        qfilter = None
        if category_filter:
            qfilter = Filter(
                must=[FieldCondition(
                    key="task_category",
                    match=MatchValue(value=category_filter),
                )]
            )
        # Fetch wider candidate set for re-ranking
        response = self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            limit=min(20, max(top_k * 4, 10)),
            query_filter=qfilter,
            with_payload=True,
        )
        candidates = response.points
        scored = []
        for h in candidates:
            p = h.payload
            sim = h.score
            sr  = p.get("success_rate", 0.0)
            r   = self._recency_score(p.get("recency_ts", int(time.time())))
            c   = p.get("confidence", 0.0)
            composite = alpha*sim + beta*sr + gamma*r + delta*c
            p["_sim_score"]   = round(sim, 4)
            p["_final_score"] = round(composite, 4)
            p["_sr"]          = sr
            p["_recency"]     = round(r, 4)
            scored.append((composite, p))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:top_k]]

    def count(self) -> int:
        return self.client.count(collection_name=COLLECTION).count

    def load_synthetic_memories(self, path: str):
        """Seed the store with the Phase 1 synthetic memory bank."""
        import json
        with open(path) as f:
            memories = json.load(f)
        for mem in memories:
            # Qdrant requires valid UUIDs — generate one and store original ID in payload
            mem_id = str(uuid.uuid4())
            original_id = mem.get("memory_id", mem_id)
            vector = self.encoder.encode(mem["reflection"]).tolist()
            payload = {
                "reflection":      mem["reflection"],
                "task_category":   mem["task_category"],
                "success_rate":    float(mem["success_rate"]),
                "times_retrieved": int(mem["times_retrieved"]),
                "times_helpful":   int(mem["times_helpful"]),
                "confidence":      float(mem["confidence"]),
                "recency_ts":      int(mem["recency_ts"]),
                "memory_id":       mem_id,
                "original_id":     original_id,
            }
            self.client.upsert(
                collection_name=COLLECTION,
                points=[PointStruct(id=mem_id, vector=vector, payload=payload)],
            )
        print(f"Loaded {len(memories)} synthetic memories into store.")
