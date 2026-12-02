"""
memory_store.py
In-memory Qdrant collection with the full reliability payload schema.
Handles: embed, upsert, retrieve (similarity-only and reliability-aware).

Changes vs. the first version
-----------------------------
* Retrieval key. Memories were embedded by their *reflection text* (English)
  but queried with *buggy code*, giving cosine ~0.3 for everything, so the
  similarity term could not tell memories apart. Each memory is now keyed by
  the code of the task it came from (`key="problem"`, default), so retrieval
  is code-to-code. `key="reflection"` reproduces the old behaviour.
* Smoothed success rate. A new memory had SR = 0, so with beta > 0 it could
  never outrank the first few memories, which then got retrieved forever
  (5 distinct memories in the old 20-episode ablation). SR is now the
  posterior mean (helpful + a) / (retrieved + a + b); with a = b = 1 a new
  memory starts at 0.5 and moves as evidence arrives.
* Recency in episodes. Wall-clock decay with lambda=0.01/day gave R = 0.9995
  for every memory within one run, so gamma was a constant. Recency is now
  R = exp(-lambda_ep * (episodes since the memory was written)).
* Relevance gate. The composite score only re-ranks the top `candidate_k`
  memories by similarity, so a high-SR memory about an unrelated bug cannot
  win on reliability alone.
"""

import json
import math
import time
import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams,
)

COLLECTION = "episodic_memory"
EMBED_DIM = 384               # all-MiniLM-L6-v2
LAMBDA_EP = 0.02              # recency decay per episode (half-life ~35 episodes)
PRIOR_A, PRIOR_B = 1.0, 1.0   # Beta prior on success rate

_ENCODER = None


def get_encoder():
    """Load the sentence-transformer once per process (shared across stores)."""
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
    return _ENCODER


def smoothed_sr(helpful: int, retrieved: int, a: float = PRIOR_A, b: float = PRIOR_B) -> float:
    return (helpful + a) / (retrieved + a + b)


class MemoryStore:
    """
    Each memory point has:
      - vector:  embedding of the retrieval key (task code by default)
      - payload: reliability schema (counts, SR, confidence, timestamps, ...)
    """

    def __init__(self, key: str = "problem", candidate_k: int = 10, lambda_ep: float = LAMBDA_EP):
        assert key in ("problem", "reflection")
        self.key = key
        self.candidate_k = candidate_k
        self.lambda_ep = lambda_ep
        self.client = QdrantClient(":memory:")
        self.encoder = get_encoder()
        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        self.clock = 0   # current episode number, advanced by the agent

    def tick(self):
        self.clock += 1

    # ------------------------------------------------------------------ #
    #  Write                                                               #
    # ------------------------------------------------------------------ #
    def add_memory(self, reflection: str, task_category: str, confidence: float,
                   problem_code: str = "", source_task: str = "",
                   from_success: Optional[bool] = None) -> str:
        mem_id = str(uuid.uuid4())
        key_text = problem_code if (self.key == "problem" and problem_code) else reflection
        vector = self.encoder.encode(key_text).tolist()
        payload = {
            "reflection":      reflection,
            "task_category":   task_category,
            "success_rate":    smoothed_sr(0, 0),
            "times_retrieved": 0,
            "times_helpful":   0,
            "confidence":      float(confidence),
            "recency_ts":      int(time.time()),
            "created_episode": self.clock,
            "source_task":     source_task,
            "from_success":    from_success,
            "memory_id":       mem_id,
        }
        self.client.upsert(collection_name=COLLECTION,
                           points=[PointStruct(id=mem_id, vector=vector, payload=payload)])
        return mem_id

    def update_sr(self, mem_id: str, was_helpful: bool):
        res = self.client.retrieve(collection_name=COLLECTION, ids=[mem_id], with_payload=True)
        if not res:
            return
        p = res[0].payload
        tr = int(p["times_retrieved"]) + 1
        th = int(p["times_helpful"]) + (1 if was_helpful else 0)
        self.client.set_payload(
            collection_name=COLLECTION,
            payload={"times_retrieved": tr, "times_helpful": th,
                     "success_rate": round(smoothed_sr(th, tr), 4)},
            points=[mem_id],
        )

    # ------------------------------------------------------------------ #
    #  Read                                                                #
    # ------------------------------------------------------------------ #
    def _recency(self, payload: dict) -> float:
        age = max(0, self.clock - int(payload.get("created_episode", self.clock)))
        return math.exp(-self.lambda_ep * age)

    def _search(self, query: str, limit: int, category_filter: Optional[str]):
        qfilter = None
        if category_filter:
            qfilter = Filter(must=[FieldCondition(key="task_category",
                                                  match=MatchValue(value=category_filter))])
        return self.client.query_points(
            collection_name=COLLECTION, query=self.encoder.encode(query).tolist(),
            limit=limit, query_filter=qfilter, with_payload=True,
        ).points

    def _annotate(self, hit, alpha=1.0, beta=0.0, gamma=0.0, delta=0.0) -> dict:
        p = dict(hit.payload)
        sim = max(0.0, float(hit.score))
        sr = float(p.get("success_rate", smoothed_sr(0, 0)))
        r = self._recency(p)
        c = float(p.get("confidence", 0.5))
        p.update(_sim_score=round(sim, 4), _sr=round(sr, 4), _recency=round(r, 4),
                 _final_score=round(alpha * sim + beta * sr + gamma * r + delta * c, 4))
        return p

    def retrieve_similarity_only(self, query: str, top_k: int = 3,
                                 category_filter: Optional[str] = None) -> list[dict]:
        """Baseline B: top-k by cosine similarity only."""
        return [self._annotate(h) for h in self._search(query, top_k, category_filter)]

    def retrieve_reliability_aware(self, query: str, top_k: int = 3,
                                   alpha: float = 0.4, beta: float = 0.3,
                                   gamma: float = 0.2, delta: float = 0.1,
                                   category_filter: Optional[str] = None) -> list[dict]:
        """
        Our method (Eq. 1): re-rank the top `candidate_k` by similarity with
        Score = alpha*sim + beta*SR + gamma*R + delta*C.
        """
        hits = self._search(query, max(self.candidate_k, top_k), category_filter)
        scored = [self._annotate(h, alpha, beta, gamma, delta) for h in hits]
        scored.sort(key=lambda p: p["_final_score"], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return self.client.count(collection_name=COLLECTION).count

    def export(self) -> list[dict]:
        """All memories with payload — saved after each run for analysis."""
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(collection_name=COLLECTION, limit=256,
                                             offset=offset, with_payload=True)
            out.extend(p.payload for p in pts)
            if offset is None:
                return out

    def load_synthetic_memories(self, path: str):
        """Seed the store with the Phase 1 synthetic memory bank (keyed by reflection)."""
        with open(path) as f:
            memories = json.load(f)
        for mem in memories:
            mem_id = str(uuid.uuid4())
            tr, th = int(mem["times_retrieved"]), int(mem["times_helpful"])
            payload = {
                "reflection":      mem["reflection"],
                "task_category":   mem["task_category"],
                "success_rate":    round(smoothed_sr(th, tr), 4),
                "times_retrieved": tr,
                "times_helpful":   th,
                "confidence":      float(mem["confidence"]),
                "recency_ts":      int(mem["recency_ts"]),
                "created_episode": self.clock,
                "source_task":     "synthetic",
                "from_success":    None,
                "memory_id":       mem_id,
                "original_id":     mem.get("memory_id", mem_id),
            }
            self.client.upsert(collection_name=COLLECTION, points=[PointStruct(
                id=mem_id, vector=self.encoder.encode(mem["reflection"]).tolist(), payload=payload)])
        print(f"Loaded {len(memories)} synthetic memories into store.")
