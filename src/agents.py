"""
agents.py
Three agents sharing one LLM backbone, one prompt and one memory-writing
procedure. The ONLY variable between them is the retrieval policy.

Baseline A: No Memory
Baseline B: Similarity-Only retrieval (standard episodic memory)
OurAgent:   Reliability-Aware retrieval (Equation 1)
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from llm_client import LLMClient
from memory_store import MemoryStore
from task_scorer import score_with_detail

_KEEP = ("memory_id", "reflection", "task_category", "source_task", "times_retrieved",
         "times_helpful", "confidence", "created_episode", "from_success",
         "_sim_score", "_sr", "_recency", "_final_score", "success_rate")


def _slim(mem: dict) -> dict:
    return {k: mem.get(k) for k in _KEEP}


@dataclass
class EpisodeLog:
    """One episode = one task attempt by one agent."""
    episode_id:         int
    task_id:            str
    bug_category:       str
    agent_name:         str
    success:            bool
    error:              Optional[str]
    retrieved_memories: list[dict]
    reflection:         str
    confidence:         float
    confidence_reason:  str
    attempt_code:       str
    latency_s:          float
    phase:              str = "eval"
    seed:               Optional[int] = None
    source_task:        str = ""
    source:             str = ""
    is_control:         bool = False
    model_used:         Optional[str] = None
    # retrieval analysis: what each policy would put at rank 1 (by memory ID)
    sim_top1_id:        Optional[str] = None
    rel_top1_id:        Optional[str] = None
    sim_topk_ids:       list[str] = field(default_factory=list)
    top1_sim_score:     float = 0.0
    top1_rel_score:     float = 0.0
    memory_bank_size:   int = 0


class _Agent:
    name = "agent"
    policy = "none"   # none | similarity | reliability

    def __init__(self, llm: LLMClient, memory: Optional[MemoryStore] = None, top_k: int = 3,
                 alpha: float = 0.4, beta: float = 0.3, gamma: float = 0.2, delta: float = 0.1):
        self.llm, self.memory, self.top_k = llm, memory, top_k
        self.alpha, self.beta, self.gamma, self.delta = alpha, beta, gamma, delta

    # -------------------------------------------------------------- #
    def _retrieve(self, query: str):
        """Returns (memories given to the LLM, sim-only top-k, reliability top-k)."""
        if self.memory is None or self.memory.count() == 0:
            return [], [], []
        sim = self.memory.retrieve_similarity_only(query, top_k=self.top_k)
        rel = self.memory.retrieve_reliability_aware(
            query, top_k=self.top_k, alpha=self.alpha, beta=self.beta,
            gamma=self.gamma, delta=self.delta)
        used = sim if self.policy == "similarity" else rel
        return used, sim, rel

    def run_episode(self, episode_id: int, problem: dict, phase: str = "eval",
                    seed: Optional[int] = None) -> EpisodeLog:
        t0 = time.time()
        if self.memory is not None:
            self.memory.tick()
        query = problem["prompt"]
        used, sim, rel = self._retrieve(query)

        attempt = self.llm.attempt_task(buggy_code=problem["prompt"],
                                        test_code=problem["test"], memories=used)
        model_used = self.llm.last_model
        result = score_with_detail(attempt, problem["test"])

        reflection, confidence, reason = "", 0.0, ""
        if self.memory is not None:
            # credit every memory that was shown to the LLM
            for m in used:
                self.memory.update_sr(m["memory_id"], was_helpful=result["success"])
            reflection = self.llm.reflect(
                buggy_code=problem["prompt"], corrected_code=result["clean_code"],
                success=result["success"], bug_category=problem["bug_category"],
                error=result["error"])
            confidence, reason = self.llm.estimate_confidence(
                reflection=reflection, bug_category=problem["bug_category"],
                task_context=problem["prompt"][:300])
            self.memory.add_memory(
                reflection=reflection, task_category=problem["bug_category"],
                confidence=confidence, problem_code=problem["prompt"],
                source_task=problem.get("source_task", problem["task_id"]),
                from_success=result["success"])

        return EpisodeLog(
            episode_id=episode_id,
            task_id=problem["task_id"],
            bug_category=problem["bug_category"],
            agent_name=self.name,
            success=result["success"],
            error=result["error"],
            retrieved_memories=[_slim(m) for m in used],
            reflection=reflection,
            confidence=confidence,
            confidence_reason=reason,
            attempt_code=attempt,
            latency_s=round(time.time() - t0, 2),
            phase=phase,
            seed=seed,
            source_task=problem.get("source_task", problem["task_id"]),
            source=problem.get("source", "handwritten"),
            is_control=bool(problem.get("is_control", False)),
            model_used=model_used,
            sim_top1_id=sim[0]["memory_id"] if sim else None,
            rel_top1_id=rel[0]["memory_id"] if rel else None,
            sim_topk_ids=[m["memory_id"] for m in sim],
            top1_sim_score=sim[0]["_sim_score"] if sim else 0.0,
            top1_rel_score=rel[0]["_final_score"] if rel else 0.0,
            memory_bank_size=self.memory.count() if self.memory is not None else 0,
        )


class BaselineAAgent(_Agent):
    """No memory read, no memory write (and no wasted reflection calls)."""
    name = "Baseline_A_NoMemory"
    policy = "none"

    def __init__(self, llm: LLMClient, **kw):
        super().__init__(llm, memory=None, **kw)


class BaselineBAgent(_Agent):
    """Standard episodic memory: top-k by cosine similarity. SR tracked, not used."""
    name = "Baseline_B_SimilarityOnly"
    policy = "similarity"


class OurAgent(_Agent):
    """Reliability-aware retrieval: Score = a*sim + b*SR + g*R + d*C."""
    name = "Ours_ReliabilityAware"
    policy = "reliability"
