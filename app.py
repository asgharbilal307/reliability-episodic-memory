"""
app.py — Streamlit web interface for the Reliability-Aware Episodic Memory Agent.
Run locally:  streamlit run app.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from memory_store import MemoryStore
from llm_client import LLMClient
from task_scorer import score_with_detail

# ── Page config ────────────────────────────────────────────────────────────── #
st.set_page_config(
    page_title="Reliability-Aware Episodic Memory Agent",
    page_icon="",
    layout="wide",
)

# ── CSS ────────────────────────────────────────────────────────────────────── #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --app-bg: #0b0d12;
  --panel-bg: #121722;
  --panel-soft: #171e2b;
  --border: #293244;
  --text-main: #e8edf7;
  --text-muted: #9aa6b8;
  --accent: #9b87f5;
  --accent-hover: #b3a4ff;
  --good: #45c995;
  --bad: #ff7185;
}

html, body, [class*="css"], button, input, textarea {
  font-family: 'DM Sans', sans-serif;
}
.stApp {
  background: radial-gradient(ellipse at 12% 0%, #17152b 0%, var(--app-bg) 42%);
  color: var(--text-main);
}
[data-testid="stHeader"] { background: rgba(11, 13, 18, .88); }
[data-testid="stSidebar"] {
  background: #0e121b;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div { padding-top: 1.25rem; }
.block-container { max-width: 1480px; padding-top: 2rem; padding-bottom: 3rem; }

h1, h2, h3 { color: var(--text-main) !important; letter-spacing: -.035em; }
h1 { font-weight: 800 !important; }
h2, h3 { font-weight: 700 !important; }
p, label, [data-testid="stCaptionContainer"] { color: var(--text-muted); }
hr { border-color: var(--border); }

/* Existing metric/result/memory HTML classes: class names are unchanged. */
.metric-box, .memory-card {
  background: linear-gradient(145deg, #171e2b, #111722);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px 18px;
  color: var(--text-main);
  margin: 8px 0;
}
.metric-box { box-shadow: 0 8px 24px rgba(0,0,0,.12); }
.success-box {
  background: rgba(34, 197, 139, .09);
  border: 1px solid rgba(69, 201, 149, .38);
  border-left: 4px solid var(--good);
  border-radius: 12px;
  padding: 14px 17px;
  color: #c8f5e2;
  margin: 10px 0;
}
.fail-box {
  background: rgba(255, 113, 133, .08);
  border: 1px solid rgba(255, 113, 133, .35);
  border-left: 4px solid var(--bad);
  border-radius: 12px;
  padding: 14px 17px;
  color: #ffd6dc;
  margin: 10px 0;
}

[data-testid="stMetric"] {
  background: linear-gradient(145deg, #171e2b, #111722);
  border: 1px solid var(--border);
  border-radius: 13px;
  padding: 14px 16px;
}
[data-testid="stMetricLabel"] p {
  color: var(--text-muted) !important;
  font-size: .76rem !important;
  font-weight: 700 !important;
  letter-spacing: .06em;
  text-transform: uppercase;
}
[data-testid="stMetricValue"] { color: var(--text-main) !important; font-weight: 800; }

/* Inputs retain their original Streamlit widget types and keys. */
.stTextArea textarea, .stTextInput input, .stNumberInput input {
  background: #0f141e !important;
  color: var(--text-main) !important;
  border: 1px solid #303b50 !important;
  border-radius: 10px !important;
  font-family: 'JetBrains Mono', monospace !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 1px var(--accent) !important;
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stRadio"] > div,
[data-testid="stSlider"] {
  color: var(--text-main);
}

.stButton > button, .stDownloadButton > button {
  border: 1px solid #51458b;
  border-radius: 10px;
  background: linear-gradient(135deg, #8068df, #6650bd);
  color: white;
  font-weight: 700;
  transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent-hover);
  background: linear-gradient(135deg, #927cf0, #765fd0);
  color: white;
  transform: translateY(-1px);
}
[data-testid="stExpander"] {
  background: rgba(18, 23, 34, .72);
  border: 1px solid var(--border);
  border-radius: 12px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}
code, pre { font-family: 'JetBrains Mono', monospace !important; }
::selection { background: rgba(155, 135, 245, .35); }

/* Improve button visibility and contrast */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: #7655D9 !important;
    color: #FFFFFF !important;
    border: 1px solid #9678F5 !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Force text inside buttons to remain visible */
.stButton > button *,
.stDownloadButton > button *,
[data-testid="stFormSubmitButton"] > button *,
button p,
button span,
button div {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Hover state */
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: #6040BD !important;
    color: #FFFFFF !important;
    border-color: #B19BFF !important;
}

/* Disabled buttons */
.stButton > button:disabled {
    background: #343044 !important;
    color: #D0CADF !important;
    opacity: 0.8 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Examples ───────────────────────────────────────────────────────────────── #
EXAMPLES = {
    "Off-by-one: sum_to_n": {
        "category": "off_by_one",
        "code": "def sum_to_n(n):\n    return n * (n - 1) // 2",
        "test": "assert sum_to_n(1) == 1\nassert sum_to_n(6) == 21\nassert sum_to_n(11) == 66",
    },
    "Type error: filter_integers": {
        "category": "type_error",
        "code": "def filter_integers(values):\n    return [x for x in values if type(x) == int]",
        "test": "assert filter_integers(['', 3.14, 5, -10, {}, []]) == [5, -10]",
    },
    "Logic error: circular_shift": {
        "category": "logic_error",
        "code": "def circular_shift(x, shift):\n    s = str(x)\n    if shift > len(s):\n        return s[::-1]\n    return s[:shift] + s[shift:]",
        "test": "assert circular_shift(12, 1) == '21'\nassert circular_shift(12, 2) == '12'",
    },
    "Scope error: accumulate": {
        "category": "scope_error",
        "code": "TOTAL = 0\ndef accumulate(values):\n    for v in values:\n        TOTAL += v\n    return TOTAL",
        "test": "assert accumulate([1, 2, 3]) == 6\nassert accumulate([10, 20]) == 30",
    },
}

# ── Session state defaults ─────────────────────────────────────────────────── #
if "memory" not in st.session_state:
    st.session_state.memory = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "episode_count" not in st.session_state:
    st.session_state.episode_count = 0
if "history" not in st.session_state:
    st.session_state.history = []
if "buggy_code" not in st.session_state:
    st.session_state.buggy_code = ""
if "test_code" not in st.session_state:
    st.session_state.test_code = ""
if "bug_category" not in st.session_state:
    st.session_state.bug_category = "off_by_one"

# ── Header ─────────────────────────────────────────────────────────────────── #
st.title("Reliability-Aware Episodic Memory Agent")
st.markdown(
    "An LLM debugging agent that learns from past experience. "
    "Retrieved memories are ranked by **reliability** (success rate + recency + confidence), "
    "not just semantic similarity."
)
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────── #
with st.sidebar:
    st.header("⚙️ Configuration")

    llm_provider = st.radio("LLM Provider", ["Ollama", "Local GGUF", "Groq"], horizontal=True)

    if llm_provider == "Ollama":
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
        ollama_model = st.text_input("Ollama Model", value="qwen3:4b")
        local_model_path = ""
        api_key = "ollama"
    elif llm_provider == "Local GGUF":
        local_model_path = st.text_input(
            "GGUF Model Path",
            value=os.path.expanduser("~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"),
        )
        ollama_url = "http://localhost:11434"
        ollama_model = "qwen3:4b"
        api_key = "local"
    else:
        entered_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
        )
        local_model_path = ""
        ollama_url = "http://localhost:11434"
        ollama_model = "qwen3:4b"
        api_key = entered_api_key or os.environ.get("GROQ_API_KEY", "")

    retrieval_policy = st.radio(
        "Retrieval Policy",
        ["Reliability-Aware (Ours)", "Similarity-Only (Baseline B)", "No Memory (Baseline A)"],
    )

    st.subheader("Scoring Weights")
    alpha = st.slider("α — Similarity",   0.0, 1.0, 0.4, 0.05)
    beta  = st.slider("β — Success Rate", 0.0, 1.0, 0.3, 0.05)
    gamma = st.slider("γ — Recency",      0.0, 1.0, 0.2, 0.05)
    delta = st.slider("δ — Confidence",   0.0, 1.0, 0.1, 0.05)

    st.divider()
    st.subheader("Memory Bank")
    if st.session_state.memory:
        st.success(f"✓ {st.session_state.memory.count()} memories stored")
    else:
        st.info("Initialises on first run")

    if st.button("🗑️ Reset Memory Bank"):
        st.session_state.memory = None
        st.session_state.llm = None
        st.session_state.episode_count = 0
        st.session_state.history = []
        st.success("Memory cleared.")

    st.divider()
    st.markdown(
        "**Project:** Reliability-Aware Episodic Memory  \n"
        "**Author:** Bilal Asghar  \n"
        "FAST-NUCES Lahore, 2026"
    )

# ── Main layout ────────────────────────────────────────────────────────────── #
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Input")

    # ── Example loader ─────────────────────────────────────────────────────── #
    st.markdown("**Load a built-in example:**")
    ex_cols = st.columns(2)
    for idx, (name, ex) in enumerate(EXAMPLES.items()):
        col = ex_cols[idx % 2]
        label = name.split(": ")[1]  # short label
        if col.button(f"📌 {label}", use_container_width=True):
            st.session_state.buggy_code  = ex["code"]
            st.session_state.test_code   = ex["test"]
            st.session_state.bug_category = ex["category"]
            st.session_state.code_area = ex["code"]
            st.session_state.test_area = ex["test"]
            st.rerun()

    st.divider()

    # Category selector
    cat_options = ["off_by_one", "type_error", "scope_error", "logic_error"]
    cat_index   = cat_options.index(st.session_state.bug_category) \
                  if st.session_state.bug_category in cat_options else 0
    bug_category = st.selectbox("Bug Category", cat_options, index=cat_index)

    # Text areas — values come from session state so examples load correctly
    buggy_code = st.text_area(
        "Buggy Python Function",
        value=st.session_state.buggy_code,
        height=200,
        placeholder="def sum_to_n(n):\n    return n * (n - 1) // 2",
        key="code_area",
    )
    test_code = st.text_area(
        "Test Assertions",
        value=st.session_state.test_code,
        height=100,
        placeholder="assert sum_to_n(1) == 1\nassert sum_to_n(6) == 21",
        key="test_area",
    )

    run_btn = st.button("🚀 Run Agent", type="primary", disabled=not api_key)
    if not api_key:
        st.caption("Enter a Groq API key or select Ollama in the sidebar.")

# ── Results panel ──────────────────────────────────────────────────────────── #
with col2:
    st.subheader("Results")

    if run_btn and buggy_code.strip() and test_code.strip() and api_key:

        # Init LLM
        llm_config = (
            llm_provider,
            ollama_model.strip() if llm_provider == "Ollama" else "",
            ollama_url.strip() if llm_provider == "Ollama" else "",
            local_model_path.strip() if llm_provider == "Local GGUF" else "",
        )
        if st.session_state.get("llm_config") != llm_config:
            st.session_state.llm = None
            st.session_state.llm_config = llm_config

        if st.session_state.llm is None:
            try:
                with st.spinner("Loading LLM client..."):
                    if llm_provider == "Ollama":
                        st.session_state.llm = LLMClient(
                            backend="ollama",
                            model=ollama_model.strip(),
                            ollama_url=ollama_url.strip(),
                        )
                    elif llm_provider == "Local GGUF":
                        st.session_state.llm = LLMClient(
                            backend="local",
                            model_path=os.path.expanduser(local_model_path.strip()),
                        )
                    else:
                        st.session_state.llm = LLMClient(
                            backend="api", api_key=api_key
                        )
            except Exception as exc:
                st.error(f"Could not initialise the LLM provider: {exc}")
                st.stop()

        # Init memory
        if st.session_state.memory is None:
            try:
                with st.spinner("Initialising memory store..."):
                    mem = MemoryStore()
                    synthetic_path = os.path.join(
                        os.path.dirname(__file__), "data", "synthetic_memories.json"
                    )
                    if os.path.exists(synthetic_path):
                        mem.load_synthetic_memories(synthetic_path)
                    st.session_state.memory = mem
            except Exception as exc:
                st.error(f"Could not initialise the memory store: {exc}")
                st.stop()

        llm    = st.session_state.llm
        memory = st.session_state.memory

        # Retrieve
        retrieved = []
        with st.spinner("Retrieving relevant memories..."):
            if retrieval_policy == "Reliability-Aware (Ours)":
                retrieved = memory.retrieve_reliability_aware(
                    query=buggy_code, top_k=3,
                    alpha=alpha, beta=beta, gamma=gamma, delta=delta,
                )
            elif retrieval_policy == "Similarity-Only (Baseline B)":
                retrieved = memory.retrieve_similarity_only(
                    query=buggy_code, top_k=3
                )

        # Show memories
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

        # Attempt
        try:
            with st.spinner("Agent fixing the bug..."):
                t0 = time.time()
                attempt = llm.attempt_task(
                    buggy_code=buggy_code,
                    test_code=test_code,
                    memories=retrieved,
                )
                latency = round(time.time() - t0, 2)
        except Exception as exc:
            st.error(f"The LLM request failed: {exc}")
            if llm_provider == "Ollama" and "llama-server binary not found" in str(exc):
                st.warning(
                    "The Ollama server is missing its llama-server runner. "
                    "You can use Local GGUF now, or reinstall Ollama with "
                    "`curl -fsSL https://ollama.com/install.sh | sh` (sudo password required)."
                )
            st.stop()

        # Score
        result = score_with_detail(attempt, test_code)
        success = result["success"]

        st.markdown("**Corrected Function**")
        st.code(result["clean_code"] or attempt, language="python")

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

        # Reflect + confidence
        with st.spinner("Generating reflection..."):
            reflection = llm.reflect(
                buggy_code=buggy_code,
                corrected_code=attempt,
                success=success,
                bug_category=bug_category,
                error=result["error"],
            )
            confidence, reason = llm.estimate_confidence(
                reflection=reflection,
                bug_category=bug_category,
                task_context=buggy_code[:200],
            )

        # Update SR + store new memory
        for m in retrieved:
            mid = m.get("memory_id")
            if mid:
                memory.update_sr(mid, was_helpful=success)
        memory.add_memory(
            reflection=reflection,
            task_category=bug_category,
            confidence=confidence,
            problem_code=buggy_code,
            source_task=buggy_code,
            from_success=success,
        )
        st.session_state.episode_count += 1

        st.markdown("**Lesson Learned**")
        st.markdown(
            f'<div class="metric-box">'
            f'💬 {reflection}<br><br>'
            f'<b>Confidence:</b> {confidence:.2f} — <i>{reason}</i>'
            f'</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Latency", f"{latency}s")
        m2.metric("Confidence", f"{confidence:.2f}")
        m3.metric("Total Memories", memory.count())

        st.session_state.history.append({
            "Episode": st.session_state.episode_count,
            "Category": bug_category,
            "Policy": retrieval_policy.split(" ")[0],
            "Success": "✅" if success else "❌",
            "Confidence": f"{confidence:.2f}",
        })

    elif run_btn and (not buggy_code.strip() or not test_code.strip()):
        st.warning("Please enter both a buggy function and test assertions.")
    elif not run_btn:
        st.info("Load an example or paste your code, then click Run Agent.")

# ── Session history ─────────────────────────────────────────────────────────── #
if st.session_state.history:
    st.divider()
    st.subheader("📈 Session History")
    import pandas as pd
    hdf = pd.DataFrame(st.session_state.history)
    total   = len(hdf)
    success = sum(1 for h in st.session_state.history if h["Success"] == "✅")
    h1, h2, h3 = st.columns(3)
    h1.metric("Episodes Run", total)
    h2.metric("Success Rate", f"{success/total:.0%}")
    h3.metric("Memory Bank Size",
              st.session_state.memory.count() if st.session_state.memory else 0)
    st.dataframe(hdf, use_container_width=True, hide_index=True)
