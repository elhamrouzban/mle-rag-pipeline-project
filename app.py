"""Northstar support assistant: chat web UI.

    uv run streamlit run app.py

The page only displays; every answer comes from src.chat.ChatService, which
runs the same frozen pipeline as ``python -m src ask``.
"""

import streamlit as st

from src.chat import ChatService
from src.config import TOP_K

st.set_page_config(page_title="Northstar Support Assistant", page_icon="🧭", layout="centered")

STATUS = {
    "answered": ("✅ Answered from policy", "green"),
    "abstained": ("⚠️ Not enough evidence: abstained", "orange"),
    "guard": ("🛡️ Stopped by the input guard", "gray"),
}
EXAMPLES = [
    "How should my integration handle rate limiting from the Northstar API?",
    "Where should I open a ticket to replace a lost authenticator?",
    "Is there a discounted subscription rate for students?",
]


@st.cache_resource(show_spinner="Loading models (first start only)…")
def service() -> ChatService:
    return ChatService()


def show_reply(msg: dict) -> None:
    label, color = STATUS.get(msg["status"], (msg["status"], "gray"))
    st.markdown(f":{color}-badge[{label}]")
    st.markdown(msg["text"])
    evidence = msg.get("evidence", [])
    details = [f"{msg['mode'] or '-'}", f"{msg['seconds']:.1f} s"]
    if msg.get("reason"):
        details.append(f"reason: {msg['reason']}")
    st.caption(" · ".join(details))
    cited = [ev for ev in evidence if ev["document_id"] in msg["citations"]]
    if cited:
        st.markdown("**Sources:** " + ", ".join(f"{ev['title']} `{ev['document_id']}`" for ev in cited))
        with st.expander("Show source text"):
            for ev in cited:
                st.markdown(f"**{ev['title']}** `{ev['document_id']}`")
                st.text(ev["text"])


def to_message(reply) -> dict:
    a = reply.answer
    return {
        "role": "assistant", "status": a.status, "text": a.text, "citations": a.citations,
        "reason": a.reason, "mode": a.mode, "seconds": reply.seconds,
        "evidence": [{"document_id": e.document_id, "title": e.title, "text": e.text}
                     for e in a.evidence],
    }


chat = service()
messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Settings")
    options = chat.providers()
    default = options.index("ollama") if "ollama" in options else 0
    provider = st.selectbox(
        "Answer generator", options, index=default,
        help="extractive: quotes the best sentences, no LLM. "
             "ollama: local LLM (needs `ollama serve`). Others need an API key in .env.",
    )
    st.markdown(
        f"**Pipeline (frozen)**  \n"
        f"Hybrid search (MPNet + BM25) → safety filter → re-ranking → top {TOP_K} "
        f"→ evidence check → cited answer or abstain."
    )
    st.caption("Each question is answered on its own; the assistant has no chat memory. "
               "If the LLM fails, the extractive generator answers instead.")
    if st.button("Clear chat", use_container_width=True):
        messages.clear()
        st.rerun()

st.title("🧭 Northstar Support Assistant")
st.caption("Answers only from the approved knowledge base, with source citations.")

for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            show_reply(msg)
        else:
            st.markdown(msg["text"])

question = st.chat_input("Ask about billing, accounts, privacy, programmes or the API…")
if not messages and not question:
    st.markdown("**Try an example:**")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            question = example

if question:
    messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the policies…"):
            msg = to_message(chat.ask(question, provider))
        show_reply(msg)
    messages.append(msg)
    st.rerun()
