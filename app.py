"""Doc-Chat — Streamlit entry point.

Full RAG: upload → chunk → embed → index → chat → condense → retrieve →
cited answer, with multi-turn follow-ups.

Two run modes:
- LOCAL (embedding model present): upload your own docs, ask anything.
- DEMO (lightweight host, no model): prebuilt index over sample docs;
  pick from precomputed sample questions. Everything downstream of
  retrieval — grounding, citations, the answer — is fully live.
"""

import streamlit as st

import config
from app.ingest import loader
from app.ingest.chunker import chunk_units
from app.generate.conversation import Conversation, condense_question
from app.generate.answerer import generate_answer, llm_available
from app.demo import (demo_mode_enabled, demo_index_available, load_demo_store,
                      load_demo_query_vectors, SAMPLE_QUESTIONS)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90MB)...")
def get_embedder():
    from app.embed import embedder
    return embedder


def build_index(uploads):
    all_units = []
    for up in uploads:
        data = up.getvalue()
        ok, msg = loader.validate_upload(up.name, len(data))
        if not ok:
            st.error(f"{up.name}: {msg}")
            continue
        saved = loader.save_upload(data, up.name)
        try:
            all_units.extend(loader.load_document(saved, up.name))
        except Exception as exc:  # noqa: BLE001
            st.error(f"{up.name}: could not read — {exc}")
    if not all_units:
        return None, 0
    chunks = chunk_units(all_units)
    if not chunks:
        return None, 0
    embedder = get_embedder()
    from app.retrieve.store import VectorStore
    with st.spinner(f"Embedding {len(chunks)} chunks..."):
        vectors = embedder.embed_texts([c.text for c in chunks])
        store = VectorStore()
        store.add(vectors, chunks)
    return store, len(chunks)


def history_text(conv: Conversation) -> str:
    return "\n".join(f"Q: {t.question}\nA: {t.answer[:200]}"
                     for t in conv.recent(3))


def render_answer(store, question: str, query_vec, conv: Conversation) -> None:
    results = store.search(query_vec, k=config.TOP_K)
    chunks = [c for c, _ in results]
    with st.spinner("Reading the relevant passages..."):
        answer = generate_answer(question, chunks, history=history_text(conv))
    if not answer.ok:
        st.error(answer.error)
        return
    st.write(answer.text)
    with st.expander(f"📎 Sources ({len(results)} passages)"):
        for i, (chunk, score) in enumerate(results, 1):
            st.markdown(f"**[{i}] {chunk.citation()}** · relevance {score:.2f}")
            st.text(chunk.text[:400] + ("…" if len(chunk.text) > 400 else ""))
            if i < len(results):
                st.divider()
    conv.add(question, answer.text)


def main() -> None:
    st.set_page_config(page_title="Doc-Chat", page_icon="📄", layout="wide")
    st.title("📄💬 Doc-Chat")
    st.caption("Chat with your documents — answers cite their sources and never "
               "invent facts that aren't in your files.")

    if "conversation" not in st.session_state:
        st.session_state.conversation = Conversation()
    conv = st.session_state.conversation

    if not llm_available():
        st.warning("⚠️ Set ANTHROPIC_API_KEY in your environment to enable answers.")

    demo = demo_mode_enabled()

    # ----- DEMO MODE -----
    if demo:
        st.info("🎭 **Demo mode** — on a lightweight host the embedding model is "
                "precomputed for two sample documents (an employee handbook and a "
                "product FAQ). Pick a question below. Run locally to chat with your "
                "own documents and type freely — see the GitHub repo.")
        if not demo_index_available():
            st.error("Demo index missing. Run `python scripts/build_demo_index.py`.")
            return
        if st.session_state.get("store") is None:
            st.session_state.store = load_demo_store()
            st.session_state.demo_qvecs = load_demo_query_vectors()
        store = st.session_state.store

        for turn in conv.turns:
            with st.chat_message("user"):
                st.write(turn.question)
            with st.chat_message("assistant"):
                st.write(turn.answer)

        st.markdown("**Try a sample question:**")
        cols = st.columns(2)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"sq_{i}", use_container_width=True):
                with st.chat_message("user"):
                    st.write(q)
                with st.chat_message("assistant"):
                    render_answer(store, q, st.session_state.demo_qvecs[q], conv)
        if conv.turns and st.button("Clear conversation"):
            conv.clear(); st.rerun()
        return

    # ----- LOCAL MODE -----
    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader(
            "Upload",
            type=[e.lstrip(".") for e in sorted(config.ALLOWED_EXTENSIONS)],
            accept_multiple_files=True,
            help=f"PDF, TXT, MD, DOCX · max {config.MAX_FILE_SIZE_MB} MB each")
        if uploads:
            sig = tuple((u.name, u.size) for u in uploads)
            if st.session_state.get("doc_sig") != sig:
                store, n = build_index(uploads)
                if store is not None:
                    st.session_state.doc_sig = sig
                    st.session_state.store = store
                    st.session_state.n_chunks = n
                    conv.clear()
        if st.session_state.get("store") is not None:
            st.success(f"{st.session_state.n_chunks} chunks indexed")
        if st.button("Clear conversation"):
            conv.clear(); st.rerun()

    store = st.session_state.get("store")
    if store is None:
        st.info("👈 Upload documents in the sidebar to get started.")
        return

    for turn in conv.turns:
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            st.write(turn.answer)

    prompt = st.chat_input("Ask a question about your documents")
    if not prompt:
        return
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        search_query = condense_question(prompt, conv)
        if search_query != prompt:
            st.caption(f"🔎 interpreted as: *{search_query}*")
        embedder = get_embedder()
        qv = embedder.embed_query(search_query)
        render_answer(store, prompt, qv, conv)


if __name__ == "__main__":
    main()
