import os
import time
import json
import fitz
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="BhuAI",
    page_icon="logo.png",
    layout="wide"
)
if os.path.exists("Logo.png"):
    st.logo("Logo.png")
st.markdown("<style>[data-testid='stToolbarActions'] {display: none;}</style>", unsafe_allow_html=True)
API_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"
client = genai.Client(api_key=API_KEY)


def split_text(text, chunk_size=2500, overlap=250):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


@st.cache_resource(show_spinner="Loading BhuAI Knowledge Base...")
def build_knowledge_base():
    # 1. Load instantly from permanent cache whenever available
    if os.path.exists("kb_cache.npz") and os.path.exists("kb_meta.json"):
        with open("kb_meta.json", "r", encoding="utf-8") as f:
            saved = json.load(f)
        data = np.load("kb_cache.npz")
        cached_books = sorted({m["book"] for m in saved["metadatas"]})
        return data["embeddings"].astype(np.float32), saved["chunks"], saved["metadatas"], cached_books

    # 2. Fallback: extract text chunks from PDFs only if cache files are missing
    chunks, metadatas, book_list = [], [], []
    if os.path.exists("books"):
        for filename in sorted(os.listdir("books")):
            if filename.lower().endswith(".pdf"):
                book_list.append(filename)
                filepath = os.path.join("books", filename)
                try:
                    doc = fitz.open(filepath)
                    for page_num in range(len(doc)):
                        content = doc[page_num].get_text("text")
                        if content.strip():
                            for start in range(0, len(content), 2250):
                                chunks.append(content[start:start + 2500])
                                metadatas.append({"book": filename, "page": page_num + 1})
                    doc.close()
                except Exception as e:
                    st.warning(f"Skipping unreadable PDF: {filename} ({e})")

    if not chunks:
        return np.zeros((0, 3072), dtype=np.float32), [], [], []

    progress_bar = st.progress(0.0)
    status_text = st.empty()
    all_embeddings = []
    batch_size = 15

    for i in range(0, len(chunks), batch_size):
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
                    wait_sec = 30 * (attempt + 1)
                    status_text.warning(f"API rate limit hit — pausing {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise e
        progress_bar.progress(min(i + batch_size, len(chunks)) / len(chunks))
        time.sleep(25)

    emb_matrix = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    emb_matrix = emb_matrix / np.maximum(norms, 1e-10)

    np.savez_compressed("kb_cache.npz", embeddings=emb_matrix.astype(np.float16))
    with open("kb_meta.json", "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "metadatas": metadatas}, f)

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


# 3. Embed ONLY the new chunks (with checkpointing)
new_embeddings = []
if os.path.exists("partial_new_emb.npy"):
    new_embeddings = np.load("partial_new_emb.npy").tolist()
    print(f"Resuming new chunks from {len(new_embeddings)}/{len(new_chunks)}")

batch_size = 15
i = len(new_embeddings)
while i < len(new_chunks):
    batch = new_chunks[i:i + batch_size]
    try:

        res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        match = re.search(r'\{.*\}', res.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass

    fallback_intent = "lookup"
    q_low = query.lower()
    if "Compare" in selected_mode or any(
            w in q_low for w in [" vs ", "difference", "differentiate", "compare", " bw "]):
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
    st.title("🪨 BhuAI Controls")

    grounding_mode = st.radio(
        "🧠 Knowledge Source:",
        options=["Strict Textbook Only", "Textbook + General Geology"],
        index=0,
        help="Strict mode answers ONLY from your uploaded PDFs."
    )

    selected_book = st.selectbox(
        "📚 Filter by Book:",
        options=["All Textbooks"]
    )

    study_mode = st.radio(
        "🎯 Response Style:",
        options=[
            "Auto-Detect (Smart)",
            "Pinpoint Lookup & Card",
            "Compare & Contrast Table",
            "Exam & Viva Quiz Mode"
        ],
        index=0
    )

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN PAGE (0 spaces at left margin) ---
st.title("🪨 BhuAI: Interactive Geology Assistant")
st.caption("Ask anything ... Answers straight from the reference books")

if emb_matrix is None:
    st.warning(
        "⚠️ No searchable PDF books found! Upload searchable PDF files into your GitHub `books/` folder to get started.")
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
user_query = st.chat_input("Ask anything...")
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



