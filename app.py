import os
import re
import time
import json
import fitz
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
LOGO = next((p for p in ("Logo.png", "logo.png") if os.path.exists(p)), None)

st.set_page_config(page_title="BhuAI", page_icon=LOGO or "🪨", layout="wide")
if LOGO:
    st.logo(LOGO)
st.markdown("<style>[data-testid='stToolbarActions'] {display: none;}</style>", unsafe_allow_html=True)

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("Add GEMINI_API_KEY to your app's Secrets.")
    st.stop()
client = genai.Client(api_key=API_KEY)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)


@st.cache_resource(show_spinner="Loading BhuAI Knowledge Base...")
def build_knowledge_base():
    # 1. Load instantly from permanent cache whenever available
    if os.path.exists("kb_cache.npz") and os.path.exists("kb_meta.json"):
        with open("kb_meta.json", "r", encoding="utf-8") as f:
            saved = json.load(f)
        matrix = np.load("kb_cache.npz")["embeddings"].astype(np.float32)
        chunks, metadatas = saved["chunks"], saved["metadatas"]
        n = min(len(matrix), len(chunks), len(metadatas))
        if len(matrix) != len(chunks):
            st.warning(f"Index files don't match: {len(matrix)} embeddings for {len(chunks)} text chunks.")
        return matrix[:n], chunks[:n], metadatas[:n]

    # 2. Fallback: extract text chunks from PDFs only if cache files are missing
    chunks, metadatas = [], []
    if os.path.exists("books"):
        for filename in sorted(os.listdir("books")):
            if not filename.lower().endswith(".pdf"):
                continue
            try:
                with fitz.open(os.path.join("books", filename)) as doc:
                    for page_num, page in enumerate(doc, 1):
                        content = page.get_text("text")
                        if content.strip():
                            for start in range(0, len(content), 2250):
                                chunks.append(content[start:start + 2500])
                                metadatas.append({"book": filename, "page": page_num})
            except Exception as e:
                st.warning(f"Skipping unreadable PDF: {filename} ({e})")

    if not chunks:
        return np.zeros((0, 3072), dtype=np.float32), [], []

    progress_bar = st.progress(0.0)
    status_text = st.empty()
    all_embeddings = []
    batch_size = 15

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        done = min(i + batch_size, len(chunks))
        status_text.caption(f"Indexing textbook chunks ({done}/{len(chunks)})...")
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
                limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                if not limited or attempt == 4:  # never skip a batch silently
                    raise
                wait_sec = 30 * (attempt + 1)
                status_text.warning(f"API rate limit hit — pausing {wait_sec}s...")
                time.sleep(wait_sec)
        progress_bar.progress(done / len(chunks))
        time.sleep(25)

    emb_matrix = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    emb_matrix = emb_matrix / np.maximum(norms, 1e-10)

    np.savez_compressed("kb_cache.npz", embeddings=emb_matrix.astype(np.float16))
    with open("kb_meta.json", "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "metadatas": metadatas}, f)

    progress_bar.empty()
    status_text.empty()
    return emb_matrix, chunks, metadatas


def search_books(query, emb_matrix, chunks, metadatas, selected_book="All Textbooks", top_k=4):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    q_vec = np.array(res.embeddings[0].values, dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

    results = []
    for idx in np.argsort(np.dot(emb_matrix, q_vec))[::-1]:
        meta = metadatas[idx]
        if selected_book != "All Textbooks" and meta["book"] != selected_book:
            continue
        results.append({"text": chunks[idx], "metadata": meta})
        if len(results) == top_k:
            break
    return results


def ask_json(prompt, pattern):
    """Ask the model for JSON and return it, or None if that fails."""
    try:
        res = client.models.generate_content(model=MODEL, contents=prompt)
        match = re.search(pattern, res.text, re.DOTALL)
        return json.loads(match.group(0)) if match else None
    except Exception:
        return None


def analyze_user_query(query, selected_mode):
    prompt = f"""Analyze this geology user query: "{query}"
    User selected mode in UI: "{selected_mode}"

    Return ONLY a valid JSON object with:
    - "intent": "compare" if comparing two or more items (e.g. 'vs', 'differentiate', 'difference', 'bw', or if UI mode is Compare), "quiz" if asking for questions/test (or if UI mode is Quiz), otherwise "lookup".
    - "search_terms": a list of 1 to 3 distinct search queries to retrieve the best textbook pages."""
    plan = ask_json(prompt, r"\{.*\}")
    if plan and plan.get("search_terms"):
        return plan

    q_low = query.lower()
    intent = "lookup"
    if "Compare" in selected_mode or any(w in q_low for w in [" vs ", "differen", "compare", " bw "]):
        intent = "compare"
    elif "Quiz" in selected_mode or any(w in q_low for w in ["mcq", "question", "quiz", "viva"]):
        intent = "quiz"
    return {"intent": intent, "search_terms": [query]}


def render_pdf_page(book_name, page_num):
    filepath = os.path.join("books", book_name)
    if not os.path.exists(filepath):
        return None
    with fitz.open(filepath) as doc:
        return doc[page_num - 1].get_pixmap(dpi=150).tobytes("png")


def extract_coordinates(text_answer):
    data = ask_json(f"""Analyze the geology text below. If it discusses a specific real-world geological formation, basin, mountain belt, or mine with a known geographic location, return ONLY a valid JSON object like {{"lat": 21.15, "lon": 79.08, "name": "Deccan Traps"}}.
    If no specific geographic location is discussed, return ONLY {{"lat": null, "lon": null, "name": null}}.

    Text: {text_answer[:1500]}""", r"\{.*\}")
    if data and data.get("lat") is not None and data.get("lon") is not None:
        return data
    return None


def generate_followups(query, answer_text):
    data = ask_json(f"""Based on this geology Q&A, suggest 3 short, specific follow-up questions a student or geologist would ask next.
    Return ONLY a valid JSON list of 3 strings, e.g. ["Question 1?", "Question 2?", "Question 3?"].

    User asked: {query}
    Answer summary: {answer_text[:800]}""", r"\[.*\]")
    return data[:3] if data else []


# --- LOAD DATABASE ---
emb_matrix, chunks, metadatas = build_knowledge_base()
if not chunks:
    st.warning("⚠️ No searchable PDF books found! Upload searchable PDF files into your GitHub `books/` folder.")
    st.stop()

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("🪨 BhuAI Controls")
    grounding_mode = st.radio(
        "🧠 Knowledge Source:",
        options=["Strict Textbook Only", "Textbook + General Geology"],
        help="Strict mode answers ONLY from your uploaded PDFs."
    )
    selected_book = st.selectbox(
        "📚 Filter by Book:",
        options=["All Textbooks"] + sorted({m["book"] for m in metadatas})
    )
    study_mode = st.radio(
        "🎯 Response Style:",
        options=["Auto-Detect (Smart)", "Pinpoint Lookup & Card",
                 "Compare & Contrast Table", "Exam & Viva Quiz Mode"]
    )
    st.divider()
    if st.button("🗑️ Clear Chat History", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# --- MAIN PAGE ---
st.title("🪨 BhuAI: Interactive Geology Assistant")
st.caption("Ask anything ... Answers straight from the reference books")

# --- DISPLAY CHAT HISTORY ---
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] != "assistant":
            continue
        is_last = idx == len(st.session_state.messages) - 1
        sources = message.get("sources", [])
        if sources:
            for col, src in zip(st.columns(len(sources)), sources):
                with col.expander(f"📄 Page: {src['book']} (p.{src['page']})", expanded=is_last):
                    img = render_pdf_page(src["book"], src["page"])
                    if img:
                        st.image(img, caption=f"{src['book']} - Page {src['page']}", width="stretch")
                    else:
                        st.caption("PDF not found in the books/ folder.")
        if message.get("coords"):
            c = message["coords"]
            with st.expander(f"🗺️ Locality Map: {c['name']}", expanded=is_last):
                st.map(pd.DataFrame({"lat": [c["lat"]], "lon": [c["lon"]]}), zoom=5)
        if is_last and message.get("followups"):
            st.markdown("**Explore deeper:**")
            f_cols = st.columns(len(message["followups"]))
            for f_idx, f_text in enumerate(message["followups"]):
                if f_cols[f_idx].button(f_text, key=f"fup_{idx}_{f_idx}", width="stretch"):
                    st.session_state.pending_prompt = f_text
                    st.rerun()

# --- HANDLE USER INPUT ---
typed = st.chat_input("Ask anything...")
user_query = st.session_state.pending_prompt or typed
st.session_state.pending_prompt = None

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing query & searching textbooks..."):
            try:
                plan = analyze_user_query(user_query, study_mode)
                intent = plan.get("intent", "lookup")
                search_terms = plan["search_terms"][:3]
                k_per_term = 3 if len(search_terms) > 1 else 4

                all_docs, seen_chunks = [], set()
                for term in search_terms:
                    for d in search_books(term, emb_matrix, chunks, metadatas, selected_book, k_per_term):
                        chunk_id = (d["metadata"]["book"], d["metadata"]["page"], d["text"][:50])
                        if chunk_id not in seen_chunks:
                            seen_chunks.add(chunk_id)
                            all_docs.append(d)

                context = "\n\n".join(
                    f"[Source: {d['metadata']['book']}, Page {d['metadata']['page']}]\n{d['text']}" for d in all_docs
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
                    f"{m['role'].upper()}: {m['content'][:300]}" for m in st.session_state.messages[-4:-1]
                )

                full_prompt = f"""You are an expert geology reference tutor.
{grounding_rule}
{mode_instruction}

Recent Conversation Context:
{recent_history}

Textbook Excerpts:
{context}

Current User Question: {user_query}"""

                answer_text = client.models.generate_content(model=MODEL, contents=full_prompt).text
                if not answer_text:
                    raise ValueError("The model returned an empty answer.")
            except Exception as e:
                st.error(f"Could not answer: {e}")
                st.stop()

            unique_sources = []
            for d in all_docs:
                if d["metadata"] not in unique_sources:
                    unique_sources.append(d["metadata"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": unique_sources[:2],
                "coords": extract_coordinates(answer_text),
                "followups": generate_followups(user_query, answer_text)
            })
            st.rerun()
