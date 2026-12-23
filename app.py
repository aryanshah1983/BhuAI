import os
import json
import re
import time
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="BhuAI",
    page_icon="logo.png",
    layout="wide"
)
if os.path.exists("logo.png"):
    st.logo("logo.png")
# --- INITIALIZE GEMINI CLIENT ---
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# --- SESSION STATE SETUP ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

CACHE_NPZ = "kb_cache.npz"
CACHE_META = "kb_meta.json"
PARTIAL_NPZ = "kb_partial.npz"

def split_text(text, chunk_size=1200, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def get_books_signature():
    if not os.path.exists("books"):
        os.makedirs("books")
    files = sorted([f for f in os.listdir("books") if f.lower().endswith(".pdf")])
    return [(f, os.path.getsize(os.path.join("books", f))) for f in files]

# --- BUILD & DISK-CACHE VECTOR DATABASE ---
@st.cache_resource
def build_knowledge_base():
    sig = get_books_signature()
    book_list = [f[0] for f in sig]

    if not book_list:
        return None, [], [], []

    # 1. Load instantly from permanent cache if books haven't changed
    if os.path.exists(CACHE_NPZ) and os.path.exists(CACHE_META):
        try:
            with open(CACHE_META, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("signature") == [list(x) for x in sig]:
                data = np.load(CACHE_NPZ)
                return data["embeddings"], saved["chunks"], saved["metadatas"], book_list
        except Exception:
            pass

    # 2. Extract text chunks from PDFs
    chunks = []
    metadatas = []
    for filename in book_list:
        filepath = os.path.join("books", filename)
        try:
            doc = fitz.open(filepath)
        except Exception as e:
            st.warning(f"Skipping unreadable PDF: {os.path.basename(filepath)} ({e})")
            continue

        for page_num in range(len(doc)):
            content = doc[page_num].get_text("text")
            if content.strip():
                for chunk in split_text(content):
                    chunks.append(chunk)
                    metadatas.append({"book": filename, "page": page_num + 1})
        doc.close()

    if not chunks:
        return None, [], [], []

    # 3. Resume from partial checkpoint if interrupted earlier
    all_embeddings = []
    if os.path.exists(PARTIAL_NPZ):
        try:
            pdata = np.load(PARTIAL_NPZ)
            if int(pdata["total"]) == len(chunks):
                all_embeddings = list(pdata["embeddings"])
        except Exception:
            all_embeddings = []

    progress_bar = st.progress(len(all_embeddings) / len(chunks))
    status_text = st.empty()

    # 4. Embed in safe, small batches with pacing & backoff
    batch_size = 100
    start_idx = len(all_embeddings)

    for i in range(start_idx, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        status_text.caption(f"Indexing textbook chunks ({min(i + batch_size, len(chunks))}/{len(chunks)})...")

        for attempt in range(5):
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
                )
                all_embeddings.extend([e.values for e in res.embeddings])
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait_sec = 15 * (attempt + 1)
                    status_text.warning(f"API rate limit hit — pausing {wait_sec}s before resuming ({i}/{len(chunks)})...")
                    time.sleep(wait_sec)
                else:
                    raise e

        # Save partial progress every 100 chunks
        if len(all_embeddings) % 100 == 0 or len(all_embeddings) == len(chunks):
            np.savez_compressed(
                PARTIAL_NPZ,
                embeddings=np.array(all_embeddings, dtype=np.float32),
                total=np.array(len(chunks))
            )

        progress_bar.progress(len(all_embeddings) / len(chunks))
        time.sleep(4.0)  # Gentle pacing to stay under free-tier RPM limits

    emb_matrix = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    emb_matrix = emb_matrix / np.maximum(norms, 1e-10)

    # 5. Save final permanent cache to disk
    np.savez_compressed(CACHE_NPZ, embeddings=emb_matrix)
    with open(CACHE_META, "w", encoding="utf-8") as f:
        json.dump({
            "signature": [list(x) for x in sig],
            "chunks": chunks,
            "metadatas": metadatas
        }, f)

    if os.path.exists(PARTIAL_NPZ):
        os.remove(PARTIAL_NPZ)

    progress_bar.empty()
    status_text.empty()
    return emb_matrix, chunks, metadatas, book_list

def search_books(query, emb_matrix, chunks, metadatas, selected_book="All Textbooks", top_k=4):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    q_vec = np.array(res.embeddings[0].values, dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

    scores = np.dot(emb_matrix, q_vec)
    ranked_indices = np.argsort(scores)[::-1]

    results = []
    for idx in ranked_indices:
        meta = metadatas[idx]
        if selected_book != "All Textbooks" and meta["book"] != selected_book:
            continue
        results.append({"text": chunks[idx], "metadata": meta, "score": float(scores[idx])})
        if len(results) == top_k:
            break
    return results

def analyze_user_query(query, selected_mode):
    prompt = f"""Analyze this geology user query: "{query}"
    User selected mode in UI: "{selected_mode}"
    
    Return ONLY a valid JSON object with:
    - "intent": "compare" if comparing two or more items (e.g. 'vs', 'differentiate', 'difference', 'bw', or if UI mode is Compare), "quiz" if asking for questions/test (or if UI mode is Quiz), otherwise "lookup".
    - "search_terms": a list of 1 to 3 distinct search queries to retrieve the best textbook pages."""

    try:
        res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        match = re.search(r'\{.*\}', res.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass

    fallback_intent = "lookup"
    q_low = query.lower()
    if "Compare" in selected_mode or any(w in q_low for w in [" vs ", "difference", "differentiate", "compare", " bw "]):
        fallback_intent = "compare"
    elif "Quiz" in selected_mode or any(w in q_low for w in ["mcq", "question", "quiz", "viva"]):
        fallback_intent = "quiz"
    return {"intent": fallback_intent, "search_terms": [query]}

def render_pdf_page(book_name, page_num):
    filepath = os.path.join("books", book_name)
    doc = fitz.open(filepath)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

def extract_coordinates(text_answer):
    coord_prompt = f"""Analyze the geology text below. If it discusses a specific real-world geological formation, basin, mountain belt, or mine with a known geographic location, return ONLY a valid JSON object like {{"lat": 21.15, "lon": 79.08, "name": "Deccan Traps"}}. 
    If no specific geographic location is discussed, return ONLY {{"lat": null, "lon": null, "name": null}}.

    Text: {text_answer[:1500]}"""
    try:
        res = client.models.generate_content(model="gemini-2.5-flash", contents=coord_prompt)
        match = re.search(r'\{.*\}', res.text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            if data.get("lat") is not None and data.get("lon") is not None:
                return data
    except Exception:
        pass
    return None

def generate_followups(query, answer_text):
    prompt = f"""Based on this geology Q&A, suggest 3 short, specific follow-up questions a student or geologist would ask next. 
    Return ONLY a valid JSON list of 3 strings, e.g. ["Question 1?", "Question 2?", "Question 3?"].

    User asked: {query}
    Answer summary: {answer_text[:800]}"""
    try:
        res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        match = re.search(r'\[.*\]', res.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))[:3]
    except Exception:
        pass
    return []

# --- LOAD DATABASE ---
with st.spinner("Loading BhuAI Knowledge Base..."):
    emb_matrix, chunks, metadatas, available_books = build_knowledge_base()

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.divider()
    st.subheader("💾 Save Knowledge Base Cache")
    if os.path.exists("kb_cache.npz") and os.path.exists("kb_meta.json"):
        with open("kb_cache.npz", "rb") as f:
            st.download_button(
                label="⬇️ Download kb_cache.npz",
                data=f,
                file_name="kb_cache.npz",
                mime="application/octet-stream"
            )
        with open("kb_meta.json", "rb") as f:
            st.download_button(
                label="⬇️ Download kb_meta.json",
                data=f,
                file_name="kb_meta.json",
                mime="application/json"
            )
    else:
        st.caption("Cache files will appear here once indexing finishes.")

    st.title("🪨 BhuAI Controls")

    grounding_mode = st.radio(
        "🧠 Knowledge Source:",
        ["Strict Textbook Only", "Textbook + General Geology"],
        help="Strict mode only uses your uploaded PDFs. Hybrid mode uses your PDFs first and supplements missing details with general geology knowledge."
    )

    book_options = ["All Textbooks"] + available_books
    selected_book = st.selectbox("📚 Filter by Book:", book_options)

    study_mode = st.radio(
        "🎯 Response Style:",
        ["Auto-Detect (Smart)", "Pinpoint Lookup & Card", "Compare & Contrast Table", "Exam & Viva Quiz Mode"]
    )

    st.divider()

    if st.session_state.messages:
        notes_text = "# BhuAI Geology Study Notes\n\n"
        for msg in st.session_state.messages:
            role = "QUESTION" if msg["role"] == "user" else "ANSWER"
            notes_text += f"### {role}:\n{msg['content']}\n\n---\n\n"

        st.download_button(
            label="📥 Download Study Notes (.md)",
            data=notes_text,
            file_name="geology_study_notes.md",
            mime="text/markdown",
            use_container_width=True
        )


    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN HEADER ---
st.title("🪨 BhuAI: Interactive Geology Assistant")
st.caption("Ask any question, differentiate rocks/minerals, view textbook diagrams, or generate viva quizzes directly from your PDFs.")

if emb_matrix is None:
    st.warning("⚠️ No searchable PDF books found! Upload searchable PDF files into your GitHub `books/` folder to get started.")
    st.stop()

# --- DISPLAY CHAT HISTORY ---
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = message.get("sources", [])
            if sources:
                cols = st.columns(len(sources))
                for i, src in enumerate(sources):
                    with cols[i]:
                        with st.expander(f"📄 Page: {src['book']} (p.{src['page']})"):
                            img = render_pdf_page(src["book"], src["page"])
                            st.image(img, caption=f"{src['book']} - Page {src['page']}", use_container_width=True)

            if message.get("coords"):
                c = message["coords"]
                with st.expander(f"🗺️ Locality Map: {c['name']}"):
                    df = pd.DataFrame({"lat": [c["lat"]], "lon": [c["lon"]]})
                    st.map(df, zoom=5)

            if idx == len(st.session_state.messages) - 1 and message.get("followups"):
                st.markdown("**Explore deeper:**")
                f_cols = st.columns(len(message["followups"]))
                for f_idx, f_text in enumerate(message["followups"]):
                    if f_cols[f_idx].button(f_text, key=f"fup_{idx}_{f_idx}", use_container_width=True):
                        st.session_state.pending_prompt = f_text
                        st.rerun()

# --- HANDLE USER INPUT ---
user_query = st.chat_input("Ask anything, compare two terms (e.g., 'Granite vs Gneiss'), or request a quiz...")
if st.session_state.pending_prompt:
    user_query = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing query & searching textbooks..."):
            plan = analyze_user_query(user_query, study_mode)
            intent = plan.get("intent", "lookup")
            search_terms = plan.get("search_terms", [user_query])

            all_docs = []
            seen_chunks = set()
            k_per_term = 3 if len(search_terms) > 1 else 4

            for term in search_terms:
                found = search_books(term, emb_matrix, chunks, metadatas, selected_book, top_k=k_per_term)
                for d in found:
                    chunk_id = (d["metadata"]["book"], d["metadata"]["page"], d["text"][:50])
                    if chunk_id not in seen_chunks:
                        seen_chunks.add(chunk_id)
                        all_docs.append(d)

            context = "\n\n".join(
                [f"[Source: {d['metadata']['book']}, Page {d['metadata']['page']}]\n{d['text']}" for d in all_docs]
            )

            if grounding_mode == "Strict Textbook Only":
                grounding_rule = """Answer using ONLY the textbook excerpts provided below. Cite [Book Name, Page X] after every fact. If any part of the answer is missing from the excerpts, explicitly state: "Not found in the uploaded geology books." Do NOT use outside knowledge."""
            else:
                grounding_rule = """Prioritize the textbook excerpts provided below and cite [Book Name, Page X] for all facts from the PDFs. If a term or detail is missing from the excerpts, supplement it accurately using standard geological knowledge and clearly tag those supplementary points as [General Geology Knowledge]."""

            if intent == "compare":
                mode_instruction = """The user is comparing or differentiating two or more geological concepts/rocks/minerals/formations.
1. Start with a clear side-by-side Markdown comparison table contrasting Origin/Petrogenesis, Texture/Fabric, Mineralogy/Composition, and Diagnostic Properties.
2. Follow with two concise sections: **Field / Hand-Specimen Differentiation** and **Microscopic / Thin-Section Differentiation**."""
            elif intent == "quiz":
                mode_instruction = """Generate 3 multiple-choice questions (MCQs) and 2 short viva-voce questions on this topic. Place the correct answers and detailed explanations at the very bottom under '### ✅ Answer Key'."""
            else:
                mode_instruction = """Provide a structured, pinpoint reference answer. If the query is about a specific mineral, rock, fossil, structure, or formation, start with a quick summary bullet list of key attributes (Formula/Composition, Classification, Diagnostic Features), followed by a thorough explanation."""

            recent_history = "\n".join(
                [f"{m['role'].upper()}: {m['content'][:300]}" for m in st.session_state.messages[-4:-1]]
            )

            full_prompt = f"""You are an expert geology reference tutor.
{grounding_rule}
{mode_instruction}

Recent Conversation Context:
{recent_history}

Textbook Excerpts:
{context}

Current User Question: {user_query}"""

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=full_prompt,
            )
            answer_text = response.text
            st.markdown(answer_text)

            unique_sources = []
            seen_pages = set()
            for d in all_docs:
                page_key = (d["metadata"]["book"], d["metadata"]["page"])
                if page_key not in seen_pages:
                    seen_pages.add(page_key)
                    unique_sources.append(d["metadata"])
                if len(unique_sources) == 2:
                    break

            coords = extract_coordinates(answer_text)
            followups = generate_followups(user_query, answer_text)

            if unique_sources:
                cols = st.columns(len(unique_sources))
                for i, src in enumerate(unique_sources):
                    with cols[i]:
                        with st.expander(f"📄 Page: {src['book']} (p.{src['page']})", expanded=True):
                            img = render_pdf_page(src["book"], src["page"])
                            st.image(img, caption=f"{src['book']} - Page {src['page']}", use_container_width=True)

            if coords:
                with st.expander(f"🗺️ Locality Map: {coords['name']}", expanded=True):
                    df = pd.DataFrame({"lat": [coords["lat"]], "lon": [coords["lon"]]})
                    st.map(df, zoom=5)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": unique_sources,
                "coords": coords,
                "followups": followups
            })
            st.rerun()

        
