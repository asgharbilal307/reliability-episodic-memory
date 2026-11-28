"""
app.py — Streamlit web interface for the Reliability-Aware Episodic Memory Agent.
Run locally:  streamlit run app.py
"""

import sys
import os
import json
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from memory_store import MemoryStore
from llm_client import LLMClient
from task_scorer import score_with_detail

# ── Page config ────────────────────────────────────────────────────────────── #
st.set_page_config(
    page_title="Reliability-Aware Episodic Memory Agent",
    page_icon="🧠",
    layout="wide",
)

# ── CSS ────────────────────────────────────────────────────────────────────── #
st.markdown("""
<style>
    .metric-box {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
        border-left: 4px solid #4C72B0;
    }
    .success-box {
        background: #efffef;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 4px solid #55A868;
    }
    .fail-box {
        background: #fff4f4;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 4px solid #C44E52;
    }
    .memory-card {
        background: #fafafa;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        border: 1px solid #e0e0e0;
        font-size: 0.9em;
    }
    h1 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────── #
if "memory" not in st.session_state:
    st.session_state.memory = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "episode_count" not in st.session_state:
    st.session_state.episode_count = 0
if "history" not in st.session_state:
    st.session_state.history = []

# ── Header ─────────────────────────────────────────────────────────────────── #
st.title("🧠 Reliability-Aware Episodic Memory Agent")
st.markdown(
    "An LLM debugging agent that learns from past experience. "
    "Retrieved memories are ranked by **reliability** (success rate + recency + confidence), "
    "not just semantic similarity."
)
st.divider()

# ── Sidebar: configuration ─────────────────────────────────────────────────── #
with st.sidebar:
    st.header("⚙️ Configuration")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get a free key at console.groq.com",
    )

    retrieval_policy = st.radio(
        "Retrieval Policy",
        ["Reliability-Aware (Ours)", "Similarity-Only (Baseline B)", "No Memory (Baseline A)"],
        help="Choose which agent to run. Reliability-Aware is the proposed method."
    )

    st.subheader("Scoring Weights (α β γ δ)")
    alpha = st.slider("α — Similarity",   0.0, 1.0, 0.4, 0.05)
    beta  = st.slider("β — Success Rate", 0.0, 1.0, 0.3, 0.05)
    gamma = st.slider("γ — Recency",      0.0, 1.0, 0.2, 0.05)
    delta = st.slider("δ — Confidence",   0.0, 1.0, 0.1, 0.05)

    total = round(alpha + beta + gamma + delta, 2)
    if abs(total - 1.0) > 0.01:
        st.warning(f"Weights sum to {total:.2f} (should be 1.0)")

    st.divider()
    st.subheader("Memory Bank")
    if st.session_state.memory:
        st.success(f"✓ {st.session_state.memory.count()} memories loaded")
    else:
        st.info("Memory initialises on first run")

    if st.button("🗑️ Reset Memory Bank"):
        st.session_state.memory = None
        st.session_state.episode_count = 0
        st.session_state.history = []
        st.success("Memory cleared.")

    st.divider()
    st.markdown("**About**")
    st.markdown(
        "Built for: *Reliability-Aware Episodic Memory for Self-Improving LLM Agents*  \n"
        "FAST-NUCES Lahore — Data Science Course Project 2026  \n"
        "Author: Bilal Asghar"
    )

# ── Main area ──────────────────────────────────────────────────────────────── #
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 Input")

    bug_category = st.selectbox(
        "Bug Category",
        ["off_by_one", "type_error", "scope_error", "logic_error"],
        help="Categorise the bug type for per-category memory retrieval"
    )

    buggy_code = st.text_area(
        "Buggy Python Function",
        height=200,
        placeholder="def sum_to_n(n):\n    return n * (n - 1) // 2",
        help="Paste the buggy function here"
    )

    test_code = st.text_area(
        "Test Assertions",
        height=100,
        placeholder="assert sum_to_n(1) == 1\nassert sum_to_n(6) == 21",
        help="Paste the failing test assertions"
    )

    # Example loader
    with st.expander("💡 Load an example"):
        example = st.selectbox("Pick an example", [
            "Off-by-one: sum_to_n",
            "Type error: filter_integers",
            "Logic error: circular_shift",
            "Scope error: accumulate",
        ])
        if st.button("Load example"):
            examples = {
                "Off-by-one: sum_to_n": (
                    "off_by_one",
                    "def sum_to_n(n):\n    return n * (n - 1) // 2",
                    "assert sum_to_n(1) == 1\nassert sum_to_n(6) == 21\nassert sum_to_n(11) == 66"
                ),
                "Type error: filter_integers": (
                    "type_error",
                    "def filter_integers(values):\n    return [x for x in values if type(x) == int]",
                    "assert filter_integers(['', 3.14, 5, -10, {}, []]) == [5, -10]"
                ),
                "Logic error: circular_shift": (
                    "logic_error",
                    "def circular_shift(x, shift):\n    s = str(x)\n    if shift > len(s):\n        return s[::-1]\n    return s[:shift] + s[shift:]",
                    "assert circular_shift(12, 1) == '21'\nassert circular_shift(12, 2) == '12'"
                ),
                "Scope error: accumulate": (
                    "scope_error",
                    "TOTAL = 0\ndef accumulate(values):\n    for v in values:\n        TOTAL += v\n    return TOTAL",
                    "assert accumulate([1, 2, 3]) == 6\nassert accumulate([10, 20]) == 30"
                ),
            }
            cat, code, test = examples[example]
            st.session_state["_ex_cat"]  = cat
            st.session_state["_ex_code"] = code
            st.session_state["_ex_test"] = test
            st.rerun()

    # Apply example if loaded
    if "_ex_code" in st.session_state:
        buggy_code   = st.session_state.pop("_ex_code")
        test_code    = st.session_state.pop("_ex_test")
        bug_category = st.session_state.pop("_ex_cat")

    run_btn = st.button("🚀 Run Agent", type="primary", disabled=not api_key)
    if not api_key:
        st.caption("Enter your Groq API key in the sidebar to enable the agent.")

with col2:
    st.subheader("📊 Results")

    if run_btn and buggy_code and test_code and api_key:

        # Initialise LLM + memory on first run
        if st.session_state.llm is None:
            with st.spinner("Loading LLM client..."):
                st.session_state.llm = LLMClient(api_key=api_key)

        if st.session_state.memory is None:
            with st.spinner("Initialising memory store..."):
                mem = MemoryStore()
                synthetic_path = os.path.join(
                    os.path.dirname(__file__), "data", "synthetic_memories.json"
                )
                if os.path.exists(synthetic_path):
                    mem.load_synthetic_memories(synthetic_path)
                st.session_state.memory = mem

        llm    = st.session_state.llm
        memory = st.session_state.memory

        # Retrieve memories
        retrieved = []
        with st.spinner("Retrieving relevant memories..."):
            if retrieval_policy == "Reliability-Aware (Ours)":
                retrieved = memory.retrieve_reliability_aware(
                    query=buggy_code, top_k=3,
                    alpha=alpha, beta=beta, gamma=gamma, delta=delta,
                )
            elif retrieval_policy == "Similarity-Only (Baseline B)":
                retrieved = memory.retrieve_similarity_only(query=buggy_code, top_k=3)
            # Baseline A: no retrieval

        # Show retrieved memories
        if retrieved:
            with st.expander(f"🗂️ Retrieved Memories ({len(retrieved)})", expanded=True):
                for i, m in enumerate(retrieved, 1):
                    sr    = m.get("success_rate", 0.0)
                    score = m.get("_final_score", 0.0)
                    sim   = m.get("_sim_score", 0.0)
                    st.markdown(
                        f'<div class="memory-card">'
                        f'<b>Memory {i}</b> &nbsp;|&nbsp; '
                        f'SR: <b>{sr:.0%}</b> &nbsp;|&nbsp; '
                        f'Sim: {sim:.3f} &nbsp;|&nbsp; '
                        f'Score: <b>{score:.3f}</b><br>'
                        f'{m["reflection"]}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
        elif retrieval_policy != "No Memory (Baseline A)":
            st.info("No memories in store yet. They accumulate as you run more episodes.")

        # Attempt task
        with st.spinner("Agent attempting the fix..."):
            t0 = time.time()
            attempt = llm.attempt_task(
                buggy_code=buggy_code,
                test_code=test_code,
                memories=retrieved,
            )
            latency = round(time.time() - t0, 2)

        # Score
        result = score_with_detail(attempt, test_code)
        success = result["success"]

        # Show corrected code
        st.markdown("**Corrected Function**")
        st.code(attempt, language="python")

        # Show verdict
        if success:
            st.markdown(
                '<div class="success-box">✅ <b>Tests passed</b> — fix is correct.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="fail-box">❌ <b>Tests failed</b><br>'
                f'<code>{result["error"]}</code></div>',
                unsafe_allow_html=True
            )

        # Reflect + confidence estimate
        with st.spinner("Generating reflection and confidence estimate..."):
            reflection = llm.reflect(
                buggy_code=buggy_code,
                corrected_code=attempt,
                success=success,
                bug_category=bug_category,
            )
            confidence, reason = llm.estimate_confidence(
                reflection=reflection,
                bug_category=bug_category,
                task_context=buggy_code[:200],
            )

        # Update SR for retrieved memories and store new one
        for m in retrieved:
            mid = m.get("memory_id")
            if mid:
                memory.update_sr(mid, was_helpful=success)
        memory.add_memory(
            reflection=reflection,
            task_category=bug_category,
            confidence=confidence,
        )
        st.session_state.episode_count += 1

        # Show reflection
        st.markdown("**Lesson Learned (stored in memory)**")
        st.markdown(
            f'<div class="metric-box">'
            f'💬 {reflection}<br><br>'
            f'<b>Confidence:</b> {confidence:.2f} &nbsp;|&nbsp; '
            f'<i>{reason}</i>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Latency", f"{latency}s")
        m2.metric("Confidence", f"{confidence:.2f}")
        m3.metric("Total Memories", memory.count())

        # Log to history
        st.session_state.history.append({
            "episode": st.session_state.episode_count,
            "task_id": bug_category,
            "policy": retrieval_policy,
            "success": success,
            "confidence": confidence,
            "reflection": reflection,
        })

    elif run_btn and (not buggy_code or not test_code):
        st.warning("Please enter both a buggy function and test assertions.")

# ── Episode History ─────────────────────────────────────────────────────────── #
if st.session_state.history:
    st.divider()
    st.subheader("📈 Session History")

    import pandas as pd
    hdf = pd.DataFrame(st.session_state.history)
    success_rate = hdf["success"].mean()

    h1, h2, h3 = st.columns(3)
    h1.metric("Episodes Run", len(hdf))
    h2.metric("Success Rate", f"{success_rate:.0%}")
    h3.metric("Memory Bank Size", st.session_state.memory.count() if st.session_state.memory else 0)

    st.dataframe(
        hdf[["episode", "task_id", "policy", "success", "confidence"]].rename(columns={
            "episode": "Episode",
            "task_id": "Category",
            "policy":  "Policy",
            "success": "Success",
            "confidence": "Confidence",
        }),
        use_container_width=True,
        hide_index=True,
    )
