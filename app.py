"""Google NotebookLM Interface for DocChat.
Run: streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import streamlit as st

from rag import library, ocr
from rag.export import chat_to_markdown
from rag.extractive import highlight_html
from rag.loader import SUPPORTED_EXTENSIONS
from rag.logger import summarize
from rag.notes import NotesManager
from rag.pipeline import RAGPipeline
from rag.podcast import PODCAST_FORMATS, PodcastScriptGenerator, PodcastSegment
from rag.studyguide import StudyGuideGenerator
from rag.suggestions import QuestionSuggester
from rag.summaries import SUMMARY_TYPES, StudioGenerator
from rag.tts import TTSEngine, available as tts_available
import urllib.parse
import re


def render_source_references(sources: list[dict], query: str) -> None:
    """Renders clean, direct references and video learning links below the answer."""
    if not sources and not query:
        return

    # Check for YouTube links in cited sources
    yt_sources = []
    doc_sources_list = []

    for s in sources:
        src = s.get("source", "")
        pg = s.get("page", "")
        unit = s.get("unit", "")
        highlight = s.get("highlight") or s.get("text", "")
        n = s.get("n", 1)

        # Check if this source is a YouTube video
        if "youtube" in src.lower():
            m = re.search(r"YouTube\s+([\w-]{11})", src, re.I)
            if not m:
                m = re.search(r"([\w-]{11})", src)
            vid = m.group(1) if m else None
            time_param = ""
            min_match = re.search(r"\d+", str(pg))
            if min_match:
                secs = int(min_match.group(0)) * 60
                time_param = f"&t={secs}s"
            yt_url = f"https://www.youtube.com/watch?v={vid}{time_param}" if vid else None
            yt_sources.append({
                "n": n,
                "title": src,
                "url": yt_url,
                "label": f"{unit} {pg}" if pg else "",
                "snippet": highlight,
            })
        else:
            doc_sources_list.append({
                "n": n,
                "title": src,
                "label": f"{unit} {pg}" if pg else "",
                "snippet": highlight,
            })

    # Curated YouTube concept search link
    clean_concept = re.sub(r'^(what is|what are|explain|can you explain|tell me about|how does|why is)\s+', '', query, flags=re.I).strip()
    clean_concept = re.sub(r'[?!.]', '', clean_concept).strip()
    if not clean_concept:
        clean_concept = query.strip()
    yt_search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_concept + ' concept tutorial explained')}"

    st.markdown("---")

    # 1. Video Recommendations Section
    st.markdown("##### 📺 Video Recommendations")
    if yt_sources:
        for yts in yt_sources:
            if yts["url"]:
                st.markdown(f"- ▶️ **Source Video**: [{yts['title']} ({yts['label']})]({yts['url']})")
    st.markdown(f"- 🔍 **Recommended Tutorial**: [Search top videos explaining *\"{clean_concept}\"* on YouTube]({yt_search_url})")

    # 2. Direct References Section
    if sources:
        st.markdown("##### 📚 References")
        for s in sources:
            pg_label = f" ({s.get('unit', 'p.')} {s.get('page', '')})" if s.get('page') else ""
            score_txt = f" • relevance: {s['score']}" if s.get('score') is not None else ""
            st.markdown(f"**[{s['n']}] {s['source']}**{pg_label}{score_txt}")
            st.markdown(
                f"<div style='font-size:0.87rem; background:rgba(255,255,255,0.03); border-left:3px solid #a8c7fa; padding:6px 12px; margin:4px 0 10px 0; border-radius:4px;'>"
                f"{highlight_html(s.get('text', ''), s.get('highlight', ''))}</div>",
                unsafe_allow_html=True,
            )

# ----------------------------------------------------------- PAGE CONFIG -----
st.set_page_config(
    page_title="NotebookLM",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="collapsed",  # Hidden by default: 3-column layout is the main UI!
)

# ---------------------------------------------------------- ICE & BLUE CSS ---
NOTEBOOKLM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

/* Global Font & Ice Background */
html, body, [class*="css"] {
    font-family: 'Outfit', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.stApp {
    background: radial-gradient(circle at 12% 15%, rgba(14, 165, 233, 0.18) 0%, transparent 45%),
                radial-gradient(circle at 88% 85%, rgba(56, 189, 248, 0.15) 0%, transparent 45%),
                radial-gradient(circle at 50% 50%, rgba(2, 132, 199, 0.08) 0%, transparent 65%),
                #070d1e !important;
    color: #f0f9ff !important;
}

/* Tighten padding to maximize 3-column workspace */
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 100% !important;
}

/* Header & Typography */
h1, h2, h3, h4, h5, h6 {
    color: #e0f2fe !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}

/* Glassmorphic Panels & Cards */
.nlm-card {
    background: rgba(12, 24, 52, 0.65) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(125, 211, 252, 0.22) !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 15, 40, 0.45) !important;
}

/* Chat Message Bubbles */
[data-testid="stChatMessage"] {
    background: rgba(14, 28, 60, 0.6) !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    border-radius: 16px !important;
    margin-bottom: 12px !important;
    backdrop-filter: blur(10px) !important;
    transition: transform 0.2s ease, border-color 0.2s ease !important;
}
[data-testid="stChatMessage"]:hover {
    border-color: rgba(56, 189, 248, 0.45) !important;
}

/* User Message Bubble - Ice Deep Gradient */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, rgba(2, 132, 199, 0.3) 0%, rgba(30, 58, 138, 0.45) 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
}

/* Assistant Message - Frosted Arctic Glass */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: rgba(10, 22, 48, 0.72) !important;
    border-left: 4px solid #38bdf8 !important;
}

/* Buttons - Glowing Ice Crystal */
.stButton > button {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.2) 0%, rgba(56, 189, 248, 0.3) 100%) !important;
    color: #e0f2fe !important;
    border: 1px solid rgba(125, 211, 252, 0.4) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 15px rgba(2, 132, 199, 0.2) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0284c7 0%, #38bdf8 100%) !important;
    color: #ffffff !important;
    border-color: #bae6fd !important;
    box-shadow: 0 0 22px rgba(56, 189, 248, 0.7) !important;
    transform: translateY(-1.5px) !important;
}

/* Primary Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284c7 0%, #38bdf8 100%) !important;
    color: #ffffff !important;
    border: 1px solid #7dd3fc !important;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.45) !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 0 28px rgba(56, 189, 248, 0.85) !important;
}

/* Floating Chat Input Bar */
[data-testid="stChatInput"] {
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 24px !important;
    background: rgba(11, 23, 50, 0.85) !important;
    backdrop-filter: blur(16px) !important;
    box-shadow: 0 4px 25px rgba(2, 132, 199, 0.2) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 30px rgba(56, 189, 248, 0.5) !important;
}
[data-testid="stChatInput"] textarea {
    color: #f0f9ff !important;
}

/* Suggestion Pills */
.nlm-pill {
    display: inline-block;
    background: rgba(14, 165, 233, 0.15) !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
    border-radius: 20px !important;
    color: #bae6fd !important;
    padding: 6px 14px !important;
    font-size: 0.85rem;
    margin: 4px;
    cursor: pointer;
    transition: all 0.2s ease !important;
}
.nlm-pill:hover {
    background: rgba(56, 189, 248, 0.3) !important;
    border-color: #38bdf8 !important;
    color: #ffffff !important;
    box-shadow: 0 0 15px rgba(56, 189, 248, 0.4) !important;
}

/* Audio Player Card - Arctic Glacial Gradient */
.nlm-audio-card {
    background: linear-gradient(135deg, rgba(14, 28, 60, 0.85) 0%, rgba(2, 132, 199, 0.2) 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 18px !important;
    padding: 18px !important;
    box-shadow: 0 8px 30px rgba(2, 132, 199, 0.25) !important;
}

/* Custom Ice Scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: rgba(7, 13, 30, 0.5);
}
::-webkit-scrollbar-thumb {
    background: rgba(56, 189, 248, 0.35);
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(56, 189, 248, 0.7);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.8);
}
</style>
"""
st.markdown(NOTEBOOKLM_CSS, unsafe_allow_html=True)

try:
    from rag import fulldoc
except ImportError:
    st.error("`rag/fulldoc.py` is missing. Ensure the rag/ directory is complete.")
    st.stop()

library.migrate_legacy()


@st.cache_resource(show_spinner="Loading collection & models...")
def get_pipeline(collection: str) -> RAGPipeline:
    return RAGPipeline(index_dir=library.path_for(collection), collection=collection)


# ------------------------------------------------------ STATE INITIALIZATION -
st.session_state.setdefault("collection", "default")
st.session_state.setdefault("chats", {})
st.session_state.setdefault("suggestions", [])
st.session_state.setdefault("podcast_script", [])
st.session_state.setdefault("podcast_audio", None)
st.session_state.setdefault("view_doc", None)
st.session_state.setdefault("studio_artifact", None)
st.session_state.setdefault("studio_artifact_title", "")
st.session_state.setdefault("flashcards", [])
st.session_state.setdefault("flashcard_idx", 0)
st.session_state.setdefault("quiz_questions", [])
st.session_state.setdefault("active_sources", {})  # source_name -> bool

# Load collections
names = library.list_collections()
if st.session_state["collection"] not in names:
    st.session_state["collection"] = names[0]
collection = st.session_state["collection"]

pipe = get_pipeline(collection)
notes_mgr = NotesManager(library.path_for(collection))
all_indexed = pipe.store.sources()

# Initialize active sources state
for src in all_indexed:
    if src not in st.session_state["active_sources"]:
        st.session_state["active_sources"][src] = True

# Clean removed sources
for src in list(st.session_state["active_sources"]):
    if src not in all_indexed:
        del st.session_state["active_sources"][src]

selected_sources = [s for s, act in st.session_state["active_sources"].items() if act]
chosen = selected_sources or None

# Calculate total words
total_chars = sum(len(p.text) for p in pipe.pages_for(chosen))
est_words = total_chars // 5


def get_chosen_text() -> str:
    pages = pipe.pages_for(chosen)
    return "\n\n".join(p.text for p in pages)


# ------------------------------------------------------------- TOP NAVBAR ----
nav_col1, nav_col2, nav_col3 = st.columns([4, 4, 3])

with nav_col1:
    n1, n2 = st.columns([1, 6])
    n1.markdown("### 📓")
    selected_col = n2.selectbox(
        "Active Notebook",
        names,
        index=names.index(collection),
        label_visibility="collapsed",
        key="nb_selector",
    )
    if selected_col != collection:
        st.session_state["collection"] = selected_col
        st.rerun()

with nav_col2:
    st.caption(f"**{len(selected_sources)}/{len(all_indexed)} sources selected** • ~{est_words:,} words • Model: {pipe.generator.describe()}")

with nav_col3:
    nb_pop = st.popover("⚙️ Notebook Settings")
    with nb_pop:
        st.subheader("Manage Notebooks")
        new_name = st.text_input("New Notebook Name")
        if st.button("Create Notebook", disabled=not new_name.strip()):
            try:
                c_name = library.create(new_name)
                st.session_state["collection"] = c_name
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        if st.button(f"Delete Current Notebook", type="secondary"):
            library.delete(collection)
            get_pipeline.clear()
            st.session_state["chats"].pop(collection, None)
            st.rerun()
        st.divider()
        st.markdown("**Search Settings**")
        mode = st.radio("Search Mode", ["Hybrid", "Semantic", "Keyword"], horizontal=True)
        k_val = st.slider("Passages (k)", 2, 8, 4)
        use_deep = st.toggle("Whole-Doc Read", value=pipe.generator.enabled, disabled=not pipe.generator.enabled)

st.divider()

# =============================================================================
# NOTEBOOKLM 3-COLUMN WORKSPACE LAYOUT: [SOURCES (1.1) | CHAT (2.2) | STUDIO (1.3)]
# =============================================================================
col_sources, col_chat, col_studio = st.columns([1.1, 2.2, 1.3], gap="medium")

# =============================================================================
# PANEL 1: SOURCES (LEFT)
# =============================================================================
with col_sources:
    st.markdown("#### 📄 Sources")

    with st.expander("➕ Add Source", expanded=len(all_indexed) == 0):
        src_tab_file, src_tab_url = st.tabs(["Upload", "Link"])
        with src_tab_file:
            uploaded = st.file_uploader(
                "Upload files",
                type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            if st.button("Ingest Uploads", type="primary", disabled=not uploaded):
                for f in uploaded:
                    with st.spinner(f"Ingesting {f.name}..."):
                        try:
                            n = pipe.ingest(f.name, f.getvalue())
                            st.session_state["active_sources"][f.name] = True
                            st.session_state["suggestions"] = []  # refresh starter questions
                        except Exception as exc:
                            st.error(f"{f.name}: {exc}")
                st.rerun()
        with src_tab_url:
            link = st.text_input("URL or YouTube link", placeholder="https://...", label_visibility="collapsed")
            if st.button("Ingest Link", disabled=not link.strip()):
                with st.spinner("Fetching..."):
                    try:
                        src_name, n = pipe.ingest_url(link)
                        st.session_state["active_sources"][src_name] = True
                        st.session_state["suggestions"] = []
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    # Select all toggle
    if all_indexed:
        all_checked = all(st.session_state["active_sources"].get(s, False) for s in all_indexed)
        if st.checkbox("Select all sources", value=all_checked, key="toggle_all_sources"):
            for s in all_indexed:
                st.session_state["active_sources"][s] = True
        elif not all_checked and st.session_state.get("toggle_all_sources_prev", False):
            for s in all_indexed:
                st.session_state["active_sources"][s] = False
        st.session_state["toggle_all_sources_prev"] = all_checked

        st.caption(f"{len(selected_sources)} of {len(all_indexed)} sources active")

        # Sources List
        for s_name, chunk_cnt in all_indexed.items():
            s_box, s_del = st.columns([5, 1])
            is_active = st.session_state["active_sources"].get(s_name, True)
            new_val = s_box.checkbox(
                f"**{s_name}** ({chunk_cnt} chunks)",
                value=is_active,
                key=f"chk_src_{s_name}",
            )
            st.session_state["active_sources"][s_name] = new_val

            if s_del.button("✕", key=f"del_src_{s_name}", help=f"Remove {s_name}"):
                pipe.remove_source(s_name)
                del st.session_state["active_sources"][s_name]
                st.rerun()

            # Clickable document viewer preview
            if s_name in pipe.pages:
                with st.expander(f"View content ({len(pipe.pages[s_name])} sections)"):
                    for p in pipe.pages[s_name]:
                        st.caption(f"{p.unit} {p.page}")
                        st.text(p.text[:400] + ("..." if len(p.text) > 400 else ""))

# =============================================================================
# PANEL 2: CHAT & THINKING ENGINE (CENTER) - ChatGPT / NotebookLM Flow
# =============================================================================
with col_chat:
    c_title, c_clear = st.columns([5, 1])
    c_title.markdown("#### 💬 Conversation")
    if c_clear.button("🗑️", help="Clear conversation history"):
        st.session_state["chats"][collection] = []
        st.session_state["suggestions"] = []
        st.rerun()

    messages = st.session_state["chats"].setdefault(collection, [])
    full_text = get_chosen_text()
    suggester = QuestionSuggester(pipe.generator)

    # Starter Questions if empty or available
    if full_text and not st.session_state["suggestions"] and not messages:
        st.session_state["suggestions"] = suggester.starter_questions(full_text, count=4)

    # 1. Main Chat Messages Container (Scrolls like ChatGPT, always above input)
    chat_container = st.container(height=560)

    with chat_container:
        # Empty State: NotebookLM Hero
        if not messages:
            st.markdown(
                """
                <div style="text-align:center; padding: 60px 20px; color:#c4c7c5;">
                    <h2 style="font-weight:400; color:#e3e3e3; margin-bottom:8px;">NotebookLM Research Chat</h2>
                    <p style="font-size:0.95rem; line-height:1.5;">Ask questions grounded directly in your sources on the left.<br>
                    Get instant direct answers, source references, and recommended tutorial videos.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Render all past messages in chronological order
        for idx, m in enumerate(messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

                # Render References and Video Recommendation for assistant answers
                if m["role"] == "assistant":
                    sources = m.get("sources", [])
                    user_q = messages[idx - 1]["content"] if idx > 0 and messages[idx - 1]["role"] == "user" else ""
                    if sources:
                        render_source_references(sources, user_q)

                    # Action bar: Pin to Notes
                    col_act1, _ = st.columns([3, 7])
                    if col_act1.button("📌 Pin to Notes", key=f"pin_m_{idx}"):
                        notes_mgr.pin_chat_answer(user_q or "Chat Response", m["content"], [s.get("source", "") for s in sources])
                        st.toast("Saved note to Studio Pinboard!", icon="📌")

    # 2. Suggested Questions Chips (Displayed right above the input bar)
    clicked_suggestion = None
    if st.session_state.get("suggestions"):
        st.caption("💡 Suggested questions:")
        s_cols = st.columns(min(len(st.session_state["suggestions"]), 4))
        for i, q in enumerate(st.session_state["suggestions"][:4]):
            if s_cols[i].button(q, key=f"sug_btn_{i}", use_container_width=True):
                clicked_suggestion = q

    # 3. Input Box (AT THE VERY BOTTOM of the chat column, like ChatGPT)
    typed_prompt = st.chat_input("Ask a question about your sources...")
    active_prompt = clicked_suggestion or typed_prompt

    # 4. Handle submission: Stream response directly INSIDE the chat_container
    if active_prompt:
        if not chosen:
            st.warning("Please select at least one active source on the left.")
        else:
            history = [{"role": m["role"], "content": m["content"]} for m in messages]

            # Render immediately inside the chat container so it appears above the input
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(active_prompt)

                with st.chat_message("assistant"):
                    started, used_llm = time.time(), False
                    sources_out: list[dict] = []

                    plan = pipe.deep_plan(chosen) if pipe.generator.enabled else "rag"

                    if pipe.generator.enabled and plan != "rag":
                        try:
                            text = st.write_stream(pipe.deep_stream(active_prompt, history, chosen)) or "(No response)"
                            used_llm = True
                        except Exception as exc:
                            text = f"Error: {exc}"
                            st.error(text)
                        sources_out = [
                            {"n": i, "source": name, "page": "full", "unit": "doc", "text": "Read complete text.", "score": 1.0}
                            for i, name in enumerate(chosen, start=1)
                        ]
                    else:
                        with st.spinner("Finding answer from sources..."):
                            ret = pipe.retrieve(active_prompt, history, k=4, mode="hybrid", rerank=False, only=chosen)

                        if ret.message:
                            text = ret.message
                            st.markdown(text)
                        elif pipe.generator.enabled:
                            try:
                                text = st.write_stream(pipe.answer_stream(ret, history)) or "(No response)"
                                used_llm = True
                            except Exception as exc:
                                text = f"Error: {exc}"
                                st.error(text)
                        else:
                            text = pipe.extractive_answer(ret)
                            st.markdown(text)

                        sources_out = ret.sources
                        pipe.log_query(active_prompt, ret, text, used_llm, time.time() - started)

                    # Show direct references and video learning links immediately
                    if sources_out:
                        render_source_references(sources_out, active_prompt)

            # Persist to message history
            messages.append({"role": "user", "content": active_prompt})
            messages.append({
                "role": "assistant",
                "content": text,
                "sources": sources_out,
            })

            # Update dynamic follow-up suggestions
            if pipe.generator.enabled and text and not text.startswith("Error"):
                st.session_state["suggestions"] = suggester.followup_questions(active_prompt, text, count=4)

            st.rerun()

# =============================================================================
# PANEL 3: STUDIO & NOTES (RIGHT)
# =============================================================================
with col_studio:
    st.markdown("#### 🎨 Studio")

    # Audio Overview Card (The signature NotebookLM feature!)
    st.markdown('<div class="nlm-audio-card">', unsafe_allow_html=True)
    st.markdown("##### 🎙️ Audio Overview")
    st.caption("Deep dive conversation between two AI hosts (Alex & Sam)")

    pod_fmt = st.selectbox(
        "Format",
        list(PODCAST_FORMATS.keys()),
        format_func=lambda k: PODCAST_FORMATS[k]["title"],
        key="pod_fmt_select",
    )
    pod_len = st.selectbox("Length", ["short", "default", "long"], index=1, key="pod_len_select")

    col_btn_script, col_btn_audio = st.columns(2)
    if col_btn_script.button("1. Write Script", type="primary", use_container_width=True):
        if not full_text:
            st.warning("Add sources first.")
        else:
            pod_gen = PodcastScriptGenerator(pipe.generator)
            with st.spinner("Generating dialogue..."):
                script = pod_gen.generate_script(full_text, format_type=pod_fmt, length=pod_len)
                st.session_state["podcast_script"] = script
                st.session_state["podcast_audio"] = None
                st.success(f"{len(script)} turns (~{pod_gen.estimate_duration_minutes(script)} min)")

    script = st.session_state.get("podcast_script", [])
    if script and col_btn_audio.button("2. Generate Audio", use_container_width=True):
        if not tts_available():
            st.error("edge-tts not installed.")
        else:
            tts = TTSEngine()
            bar = st.progress(0, text="Synthesizing audio...")

            def on_progress(c, t):
                bar.progress(c / t, text=f"Voicing line {c}/{t}...")

            with st.spinner("Rendering voices..."):
                st.session_state["podcast_audio"] = tts.synthesize_all(script, progress_cb=on_progress)
                st.success("Audio ready!")

    if st.session_state.get("podcast_audio"):
        st.audio(st.session_state["podcast_audio"], format="audio/mp3")
        st.download_button(
            "📥 Download Audio (.mp3)",
            data=st.session_state["podcast_audio"],
            file_name=f"podcast_{collection}.mp3",
            mime="audio/mp3",
            use_container_width=True,
        )

    if script:
        with st.expander("View Script Transcript"):
            for s in script:
                st.markdown(f"**{s.speaker}**: {s.text}")

    st.markdown("</div>", unsafe_allow_html=True)

    # Studio Quick-Create Grid
    st.markdown("##### Quick Create Artifacts")
    g_col1, g_col2 = st.columns(2)

    sg = StudioGenerator(pipe.generator)
    study_gen = StudyGuideGenerator(pipe.generator)

    if g_col1.button("📑 Study Guide", use_container_width=True):
        if full_text:
            with st.spinner("Creating study guide..."):
                st.session_state["studio_artifact_title"] = "Study Guide"
                st.session_state["studio_artifact"] = study_gen.generate_study_outline(full_text)

    if g_col2.button("🗂️ Briefing Doc", use_container_width=True):
        if full_text:
            with st.spinner("Writing briefing doc..."):
                st.session_state["studio_artifact_title"] = "Briefing Document"
                st.session_state["studio_artifact"] = sg.generate(full_text, "briefing")

    if g_col1.button("❓ FAQ List", use_container_width=True):
        if full_text:
            with st.spinner("Generating FAQ..."):
                st.session_state["studio_artifact_title"] = "Frequently Asked Questions"
                st.session_state["studio_artifact"] = sg.generate(full_text, "faq")

    if g_col2.button("⏳ Timeline", use_container_width=True):
        if full_text:
            with st.spinner("Extracting timeline..."):
                st.session_state["studio_artifact_title"] = "Chronological Timeline"
                st.session_state["studio_artifact"] = sg.generate(full_text, "timeline")

    if g_col1.button("📇 Flashcards", use_container_width=True):
        if full_text:
            with st.spinner("Generating cards..."):
                cards = study_gen.generate_flashcards(full_text, count=10)
                st.session_state["flashcards"] = cards
                st.session_state["flashcard_idx"] = 0
                st.session_state["studio_artifact_title"] = f"Flashcards ({len(cards)} cards)"
                st.session_state["studio_artifact"] = "\n\n".join(
                    f"**Q:** {c.front}\n\n**A:** {c.back}\n\n---" for c in cards
                )

    if g_col2.button("📖 Glossary", use_container_width=True):
        if full_text:
            with st.spinner("Extracting glossary..."):
                st.session_state["studio_artifact_title"] = "Key Terms & Glossary"
                st.session_state["studio_artifact"] = sg.generate(full_text, "glossary")

    # Render Current Artifact if generated
    if st.session_state.get("studio_artifact"):
        with st.expander(f"✨ {st.session_state['studio_artifact_title']}", expanded=True):
            st.markdown(st.session_state["studio_artifact"])
            if st.button("📌 Pin this Artifact to Notes"):
                notes_mgr.add_note(
                    title=st.session_state["studio_artifact_title"],
                    content=st.session_state["studio_artifact"],
                    category="artifact",
                    sources=chosen or [],
                )
                st.toast("Saved to Notes!", icon="📌")

    st.divider()

    # Notes & Pinboard Section
    st.markdown("##### 📌 Notes & Pinboard")
    with st.popover("➕ Add Custom Note"):
        n_title = st.text_input("Note Title")
        n_body = st.text_area("Note Content")
        if st.button("Save", disabled=not n_body.strip()):
            notes_mgr.add_note(n_title, n_body, category="note", sources=chosen or [])
            st.rerun()

    notes = notes_mgr.list_notes()
    if not notes:
        st.caption("No notes saved yet. Click '📌 Pin to Notes' on any chat response or studio artifact.")
    else:
        st.download_button(
            "📥 Export All Notes (.md)",
            data=notes_mgr.export_markdown(),
            file_name=f"notes_{collection}.md",
            mime="text/markdown",
            use_container_width=True,
        )

        for n in notes:
            with st.container():
                nc1, nc2 = st.columns([5, 1])
                badge = "📌" if n.pinned else "📝"
                nc1.markdown(f"**{badge} {n.title}**")
                if nc2.button("✕", key=f"del_n_{n.id}", help="Delete"):
                    notes_mgr.delete_note(n.id)
                    st.rerun()
                st.caption(f"_{n.created_at}_")
                st.markdown(n.content[:250] + ("..." if len(n.content) > 250 else ""))
                st.divider()
