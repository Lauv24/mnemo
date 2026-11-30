"""Web demo: chat on the left, the live memory store on the right.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import uuid
from html import escape

import streamlit as st


def _load_secrets_into_env() -> None:
    """On Streamlit Cloud, settings live in the app's Secrets box; expose them as env vars."""
    try:
        for key, value in st.secrets.items():
            if key.startswith("MNEMO_") and isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:  # no secrets file locally: fall back to .env / environment
        pass


_load_secrets_into_env()

from mnemo.agent import ChatAgent  # noqa: E402  (settings must be in env first)
from mnemo.config import Settings  # noqa: E402
from mnemo.llm import ConfigError, OpenAICompatibleLLM  # noqa: E402
from mnemo.memory import Memory, MemoryEvent  # noqa: E402

import analytics  # noqa: E402  (app/analytics.py; Streamlit puts the script folder on sys.path)

MAX_MESSAGE_CHARS = 1000

st.set_page_config(page_title="Mnemo", layout="wide")

# Colours are translucent so they read well on both the light and dark Streamlit themes.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
      html, body, [class*="css"], .stMarkdown, .stChatMessage, input, textarea, button {
        font-family: 'Inter', system-ui, sans-serif !important;
      }
      .block-container { padding-top: 2.5rem; max-width: 1280px; }
      h1, h2, h3 { font-weight: 600 !important; letter-spacing: -0.01em; }

      .brand { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.02em; margin: 0; }
      .brand-sub { opacity: .6; font-size: .85rem; margin: .15rem 0 1.25rem; }
      .section-label {
        font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
        opacity: .55; margin: 0 0 .75rem;
      }

      .mem-card {
        border: 1px solid rgba(128,128,128,.22); border-radius: 10px;
        padding: .7rem .9rem; margin-bottom: .5rem;
      }
      .mem-text { font-size: .95rem; line-height: 1.4; }
      .mem-meta { font-size: .72rem; opacity: .5; margin-top: .2rem; font-family: 'JetBrains Mono', monospace; }

      .tag {
        display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: .64rem;
        font-weight: 500; letter-spacing: .05em; padding: .1rem .4rem; border-radius: 4px;
        margin-right: .45rem; vertical-align: 1px;
      }
      /* Same hues as the analytics charts (validated categorical slots 1, 2, 3, 7).
         Text stays in ink; the colour sits on the edge and wash, never on the text. */
      .tag-ADD    { background: rgba(42,120,214,.14);  box-shadow: inset 3px 0 0 #2a78d6; }
      .tag-UPDATE { background: rgba(235,104,52,.14);  box-shadow: inset 3px 0 0 #eb6834; }
      .tag-DELETE { background: rgba(27,175,122,.14);  box-shadow: inset 3px 0 0 #1baf7a; }
      .tag-RECALL { background: rgba(98,80,214,.14);   box-shadow: inset 3px 0 0 #6250d6; }
      .tag { padding-left: .55rem; }

      .kpi { border: 1px solid rgba(128,128,128,.22); border-radius: 10px; padding: .8rem 1rem; }
      .kpi-label { font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; opacity: .55; }
      .kpi-value { font-size: 1.6rem; font-weight: 600; letter-spacing: -0.02em; margin-top: .15rem; }
      .kpi-sub { font-size: .75rem; opacity: .55; }
      .chart-title { font-size: .95rem; font-weight: 600; margin: 1.2rem 0 .1rem; }
      .chart-sub { font-size: .8rem; opacity: .6; margin-bottom: .4rem; }

      .note { font-size: .8rem; opacity: .85; margin: .25rem 0; }
      .note s { opacity: .6; }
      .empty { font-size: .88rem; opacity: .55; padding: 1rem 0; }
      .hist { font-size: .8rem; margin: .3rem 0; opacity: .85; }

      [data-testid="stChatMessageAvatarCustom"], [data-testid="stChatMessageAvatarUser"],
      [data-testid="stChatMessageAvatarAssistant"] {
        background: rgba(128,128,128,.14) !important; color: inherit !important; opacity: .8;
      }
      div[data-testid="stButton"] button[kind="tertiary"] {
        opacity: .45; padding: 0 .25rem; white-space: nowrap; font-size: .8rem; min-width: 0;
      }
      div[data-testid="stButton"] button[kind="tertiary"] p { overflow: visible; text-overflow: clip; }
      div[data-testid="stButton"] button[kind="tertiary"]:hover { opacity: 1; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def load() -> tuple[Memory, OpenAICompatibleLLM, Settings]:
    settings = Settings.from_env()
    memory = Memory.from_settings(settings)
    llm = OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.effective_chat_model)
    return memory, llm, settings


def tag(name: str) -> str:
    return f'<span class="tag tag-{name}">{name}</span>'


def event_html(e: MemoryEvent) -> str:
    if e.event == "UPDATE":
        body = f"<s>{escape(e.previous_text or '')}</s> &rarr; {escape(e.text or '')}"
    elif e.event == "DELETE":
        body = f"<s>{escape(e.previous_text or '')}</s>"
    else:
        body = escape(e.text or "")
    return f'<div class="note">{tag(e.event)}{body}</div>'


try:
    memory, chat_llm, settings = load()
except ConfigError as exc:
    st.error(str(exc))
    st.stop()

# -- sidebar -----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="brand">Mnemo</p><p class="brand-sub">Long-term memory for LLM agents</p>',
                unsafe_allow_html=True)
    if settings.public_demo:
        # Each browser session gets its own memory space; visitors never see each other.
        user_id = st.session_state.setdefault("visitor_id", f"visitor-{uuid.uuid4().hex[:12]}")
        st.markdown(
            '<div class="note">Your memories are private to this browser session and are '
            "cleared when the app restarts.</div>",
            unsafe_allow_html=True,
        )
    else:
        user_id = st.text_input("User", value="demo").strip() or "demo"
    st.write("")
    if st.button("New conversation", help="Clears the chat; long-term memory stays", use_container_width=True):
        st.session_state.pop(f"agent:{user_id}", None)
        st.session_state.pop(f"log:{user_id}", None)
        st.rerun()
    if st.button("Clear all memories", use_container_width=True):
        memory.reset(user_id)
        st.rerun()
    st.divider()
    st.caption(f"Model  \n`{settings.llm_model}`")
    st.caption(f"Embeddings  \n`{settings.embed_model}`")

agent_key, log_key = f"agent:{user_id}", f"log:{user_id}"
if agent_key not in st.session_state:
    st.session_state[agent_key] = ChatAgent(
        memory, chat_llm, user_id,
        recall_limit=settings.search_limit, min_score=settings.recall_min_score,
    )
    st.session_state[log_key] = []
agent: ChatAgent = st.session_state[agent_key]
chat_log: list[dict] = st.session_state[log_key]

chat_tab, analytics_tab = st.tabs(["Chat", "Analytics"])
with chat_tab:
    chat_col, mem_col = st.columns([3, 2], gap="large")

# -- chat --------------------------------------------------------------------------
with chat_col:
    st.markdown('<p class="section-label">Conversation</p>', unsafe_allow_html=True)
    if not chat_log:
        st.markdown(
            '<div class="empty">Tell the assistant something about yourself, start a new '
            "conversation from the sidebar, then ask what it remembers.</div>",
            unsafe_allow_html=True,
        )
    for entry in chat_log:
        avatar = ":material/person:" if entry["role"] == "user" else ":material/neurology:"
        with st.chat_message(entry["role"], avatar=avatar):
            st.markdown(entry["content"])
            if entry.get("notes"):
                st.markdown("".join(entry["notes"]), unsafe_allow_html=True)

    sent = st.session_state.get("messages_sent", 0)
    limit_reached = settings.public_demo and sent >= settings.demo_message_limit
    if limit_reached:
        st.markdown(
            f'<div class="empty">This demo allows {settings.demo_message_limit} messages per '
            "session. Clone the repo to run it without limits.</div>",
            unsafe_allow_html=True,
        )
    prompt = st.chat_input("Message", max_chars=MAX_MESSAGE_CHARS, disabled=limit_reached)
    if prompt:
        st.session_state["messages_sent"] = sent + 1
        chat_log.append({"role": "user", "content": prompt})
        try:
            with st.spinner("Thinking"):
                turn = agent.chat(prompt)
        except Exception as exc:
            chat_log.pop()
            st.session_state["messages_sent"] = sent
            if settings.public_demo:
                st.error("The model is busy (free-tier rate limit). Please try again in a minute.")
            else:
                st.error(f"LLM call failed: {exc}")
        else:
            notes = []
            if turn.recalled:
                recalled = " &middot; ".join(escape(r.text) for r in turn.recalled)
                notes.append(f'<div class="note">{tag("RECALL")}{recalled}</div>')
            notes += [event_html(e) for e in turn.events]
            chat_log.append({"role": "assistant", "content": turn.reply, "notes": notes})
            st.rerun()

# -- memory panel ------------------------------------------------------------------
with mem_col:
    records = memory.get_all(user_id)
    st.markdown(f'<p class="section-label">Memory &nbsp;{len(records)}</p>', unsafe_allow_html=True)
    if not records:
        st.markdown('<div class="empty">Nothing remembered yet.</div>', unsafe_allow_html=True)
    for r in records:
        text_col, btn_col = st.columns([3, 1], vertical_alignment="center")
        text_col.markdown(
            f'<div class="mem-card"><div class="mem-text">{escape(r.text)}</div>'
            f'<div class="mem-meta">{r.id[:8]} &middot; {r.updated_at[:16].replace("T", " ")}</div></div>',
            unsafe_allow_html=True,
        )
        if btn_col.button("Forget", key=f"del-{r.id}", type="tertiary"):
            memory.delete(r.id)
            st.rerun()

    st.write("")
    with st.expander("Change history"):
        rows = memory.history.for_user(user_id, 50)
        if not rows:
            st.markdown('<div class="empty">No changes yet.</div>', unsafe_allow_html=True)
        for h in rows:
            old, new = escape(h["old_text"] or ""), escape(h["new_text"] or "")
            body = f"<s>{old}</s> &rarr; {new}" if old and new else (f"<s>{old}</s>" if old else new)
            st.markdown(f'<div class="hist">{tag(h["event"])}{body}</div>', unsafe_allow_html=True)

# -- analytics ---------------------------------------------------------------------
with analytics_tab:
    analytics.render(memory.metrics.for_user(user_id), len(memory.get_all(user_id)),
                     settings.recall_min_score)
