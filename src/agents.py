"""
agents.py
Three agent implementations sharing identical LLM backbone and prompts.
The ONLY variable between them is the retrieval policy.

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


@dataclass
class EpisodeLog:
    """One episode = one task attempt by one agent."""
    episode_id:        int
    task_id:           str
    bug_category:      str
    agent_name:        str
    success:           bool
    error:             Optional[str]
    retrieved_memories: list[dict]
    reflection:        str
    confidence:        float
    confidence_reason: str
    attempt_code:      str
    latency_s:         float
    # retrieval analysis
    top1_sim_score:    float = 0.0
    top1_rel_score:    float = 0.0


# ------------------------------------------------------------------ #
#  Baseline A — No Memory                                              #
# ------------------------------------------------------------------ #

class BaselineAAgent:
    """
    Each episode starts with no prior context.
    No memory read, no memory write.
    """
    name = "Baseline_A_NoMemory"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run_episode(self, episode_id: int, problem: dict) -> EpisodeLog:
        t0 = time.time()
        attempt = self.llm.attempt_task(
            buggy_code=problem["prompt"],
            test_code=problem["test"],
            memories=[],
        )
        result = score_with_detail(attempt, problem["test"])
        reflection = self.llm.reflect(
            buggy_code=problem["prompt"],
            corrected_code=attempt,
            success=result["success"],
            bug_category=problem["bug_category"],
        )
        confidence, reason = self.llm.estimate_confidence(
            reflection=reflection,
            bug_category=problem["bug_category"],
            task_context=problem["prompt"][:200],
        )
        return EpisodeLog(
            episode_id=episode_id,
            task_id=problem["task_id"],
            bug_category=problem["bug_category"],
            agent_name=self.name,
            success=result["success"],
            error=result["error"],
            retrieved_memories=[],
            reflection=reflection,
            confidence=confidence,
            confidence_reason=reason,
            attempt_code=attempt,
            latency_s=round(time.time() - t0, 2),
        )


# ------------------------------------------------------------------ #
#  Baseline B — Similarity-Only                                        #
# ------------------------------------------------------------------ #

class BaselineBAgent:
    """
    Standard episodic memory: retrieve top-k by cosine similarity.
    Writes a new memory after every episode.
    SR is tracked but NOT used for retrieval.
    """
    name = "Baseline_B_SimilarityOnly"

    def __init__(self, llm: LLMClient, memory: MemoryStore, top_k: int = 3):
        self.llm    = llm
        self.memory = memory
        self.top_k  = top_k

    def run_episode(self, episode_id: int, problem: dict) -> EpisodeLog:
        t0 = time.time()

        # Retrieve
        retrieved = self.memory.retrieve_similarity_only(
            query=problem["prompt"],
            top_k=self.top_k,
        )
        retrieved_ids = [m.get("memory_id") for m in retrieved]

        # Attempt
        attempt = self.llm.attempt_task(
            buggy_code=problem["prompt"],
            test_code=problem["test"],
            memories=retrieved,
        )
        result = score_with_detail(attempt, problem["test"])

        # Update SR for retrieved memories
        for mid in retrieved_ids:
            if mid:
                self.memory.update_sr(mid, was_helpful=result["success"])

        # Reflect + confidence estimate
        reflection = self.llm.reflect(
            buggy_code=problem["prompt"],
            corrected_code=attempt,
            success=result["success"],
            bug_category=problem["bug_category"],
        )
        confidence, reason = self.llm.estimate_confidence(
            reflection=reflection,
            bug_category=problem["bug_category"],
            task_context=problem["prompt"][:200],
        )

        # Write new memory (SR starts at 0 — will be updated in future episodes)
        self.memory.add_memory(
            reflection=reflection,
            task_category=problem["bug_category"],
            confidence=confidence,
        )

        top1_sim = retrieved[0]["_sim_score"] if retrieved else 0.0

        return EpisodeLog(
            episode_id=episode_id,
            task_id=problem["task_id"],
            bug_category=problem["bug_category"],
            agent_name=self.name,
            success=result["success"],
            error=result["error"],
            retrieved_memories=retrieved,
            reflection=reflection,
            confidence=confidence,
            confidence_reason=reason,
            attempt_code=attempt,
            latency_s=round(time.time() - t0, 2),
            top1_sim_score=top1_sim,
            top1_rel_score=top1_sim,  # same for similarity-only
        )


# ------------------------------------------------------------------ #
#  Our Agent — Reliability-Aware                                       #
# ------------------------------------------------------------------ #

class OurAgent:
    """
    Retrieves memories using Equation 1:
    Score = alpha*sim + beta*SR + gamma*R + delta*C
    Writes a new memory with the LLM-estimated confidence after each episode.
    """
    name = "Ours_ReliabilityAware"

    def __init__(
        self,
        llm: LLMClient,
        memory: MemoryStore,
        top_k: int = 3,
        alpha: float = 0.4,
        beta:  float = 0.3,
        gamma: float = 0.2,
        delta: float = 0.1,
    ):
        self.llm    = llm
        self.memory = memory
        self.top_k  = top_k
        self.alpha  = alpha
        self.beta   = beta
        self.gamma  = gamma
        self.delta  = delta

    def run_episode(self, episode_id: int, problem: dict) -> EpisodeLog:
        t0 = time.time()

        # Retrieve using reliability-aware composite score
        retrieved = self.memory.retrieve_reliability_aware(
            query=problem["prompt"],
            top_k=self.top_k,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            delta=self.delta,
        )
        retrieved_ids = [m.get("memory_id") for m in retrieved]

        # Also compute what similarity-only would have returned (for gap metric)
        sim_only_top = self.memory.retrieve_similarity_only(
            query=problem["prompt"],
            top_k=1,
        )

        # Attempt
        attempt = self.llm.attempt_task(
            buggy_code=problem["prompt"],
            test_code=problem["test"],
            memories=retrieved,
        )
        result = score_with_detail(attempt, problem["test"])

        # Update SR for retrieved memories
        for mid in retrieved_ids:
            if mid:
                self.memory.update_sr(mid, was_helpful=result["success"])

        # Reflect + confidence estimate
        reflection = self.llm.reflect(
            buggy_code=problem["prompt"],
            corrected_code=attempt,
            success=result["success"],
            bug_category=problem["bug_category"],
        )
        confidence, reason = self.llm.estimate_confidence(
            reflection=reflection,
            bug_category=problem["bug_category"],
            task_context=problem["prompt"][:200],
        )

        # Write new memory with LLM-estimated confidence
        self.memory.add_memory(
            reflection=reflection,
            task_category=problem["bug_category"],
            confidence=confidence,
        )

        top1_sim = sim_only_top[0]["_sim_score"] if sim_only_top else 0.0
        top1_rel = retrieved[0]["_final_score"] if retrieved else 0.0

        return EpisodeLog(
            episode_id=episode_id,
            task_id=problem["task_id"],
            bug_category=problem["bug_category"],
            agent_name=self.name,
            success=result["success"],
            error=result["error"],
            retrieved_memories=retrieved,
            reflection=reflection,
            confidence=confidence,
            confidence_reason=reason,
            attempt_code=attempt,
            latency_s=round(time.time() - t0, 2),
            top1_sim_score=top1_sim,
            top1_rel_score=top1_rel,
        )
