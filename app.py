import os, re, json, time, html
import fitz
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

FAST_MODEL = "gemini-3.5-flash-lite"
DEEP_MODEL = "gemini-3.8-flash"
EMB_MODEL = "gemini-embedding-001"
ALL = "All Textbooks"

LOGO = next((p for p in ("Logo.png", "logo.png") if os.path.exists(p)), None)
st.set_page_config(page_title="BhuAI", page_icon=LOGO or "🪨", layout="wide")
if LOGO:
    st.logo(LOGO)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&display=swap');
.stApp{background:radial-gradient(900px 500px at 10% -5%,#3b2a8c66,transparent),radial-gradient(800px 500px at 100% 10%,#0f766e55,transparent),radial-gradient(900px 600px at 50% 110%,#92400e44,transparent),#0b1022;}
.stApp,.stApp p,.stApp li,.stApp h1,.stApp h2,.stApp h3{font-family:'Sora',sans-serif;}
[data-testid='stHeader'],[data-testid='stBottom']>div{background:transparent;}
[data-testid='stToolbarActions'],[data-testid='stStatusWidget']{display:none;}
[data-testid='stSidebar']{background:#111735ee;border-right:1px solid #ffffff18;}
[data-testid='stChatMessage']{background:#ffffff0a;border:1px solid #ffffff1a;border-radius:20px;padding:1rem 1.2rem;}
[data-testid='stChatInput']{border-radius:26px;box-shadow:0 0 28px #7c5cff55;}
.hero{font-size:clamp(2rem,5vw,3.4rem);font-weight:700;background:linear-gradient(90deg,#5eead4,#a78bfa,#fbbf24);-webkit-background-clip:text;color:transparent;}
.strata{height:10px;border-radius:9px;margin:.3rem 0 1.4rem;background:linear-gradient(90deg,#7c2d12,#d97706,#fde68a,#14b8a6,#4338ca,#a78bfa,#7c2d12);background-size:200% 100%;animation:flow 12s linear infinite;}
@keyframes flow{to{background-position:200% 0}}
.dig{text-align:center;padding:1rem}
.dig span{display:inline-block;font-size:2.2rem;margin:0 .45rem;animation:bob 1.4s ease-in-out infinite;}
@keyframes bob{50%{transform:translateY(-16px) rotate(14deg);filter:drop-shadow(0 8px 10px #5eead4)}}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.cards details{min-height:140px;padding:16px;border-radius:16px;cursor:pointer;background:linear-gradient(145deg,#312e81,#115e59);border:1px solid #ffffff33;color:#fff}
.cards details[open]{background:linear-gradient(145deg,#78350f,#581c87)}
.cards summary{font-weight:600}
@media (prefers-reduced-motion:reduce){.strata,.dig span{animation:none}}
</style>""", unsafe_allow_html=True)

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("Add GEMINI_API_KEY to .streamlit/secrets.toml (or your app's Secrets settings).")
    st.stop()
client = genai.Client(api_key=API_KEY)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)


def embed(texts, task):
    for attempt in range(5):
        try:
            res = client.models.embed_content(model=EMB_MODEL, contents=texts,
                                              config=types.EmbedContentConfig(task_type=task))
            m = np.array([e.values for e in res.embeddings], dtype=np.float32)
            return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-10)
        except Exception as e:
            if "429" not in str(e) or attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))


@st.cache_resource(show_spinner="Loading BhuAI Knowledge Base...")
def build_knowledge_base():
    if os.path.exists("kb_cache.npz") and os.path.exists("kb_meta.json"):
        with open("kb_meta.json", encoding="utf-8") as f:
            saved = json.load(f)
        matrix = np.load("kb_cache.npz")["embeddings"].astype(np.float32)
        texts, info = saved["chunks"], saved["metadatas"]
        n = min(len(matrix), len(texts), len(info))
        if len(matrix) != len(info):
            missing = sorted({m["book"] for m in info[n:]})
            st.warning(f"Index files don't match: {len(matrix)} embeddings for {len(info)} text chunks. "
                       f"Not fully searchable: {', '.join(missing) or 'none'}")
        return matrix[:n], texts[:n], info[:n]
    chunks, metas = [], []
    for name in sorted(os.listdir("books")) if os.path.isdir("books") else []:
        if not name.lower().endswith(".pdf"):
            continue
        try:
            with fitz.open(os.path.join("books", name)) as doc:
                for n, page in enumerate(doc, 1):
                    text = page.get_text("text")
                    if text.strip():
                        for s in range(0, len(text), 2250):
                            chunks.append(text[s:s + 2500])
                            metas.append({"book": name, "page": n})
        except Exception as e:
            st.warning(f"Skipping unreadable PDF: {name} ({e})")
    if not chunks:
        return None, [], []
    bar, parts = st.progress(0.0), []
    for i in range(0, len(chunks), 15):
        parts.append(embed(chunks[i:i + 15], "RETRIEVAL_DOCUMENT"))
        bar.progress(min(i + 15, len(chunks)) / len(chunks))
        time.sleep(25)
    matrix = np.vstack(parts)
    np.savez_compressed("kb_cache.npz", embeddings=matrix.astype(np.float16))
    with open("kb_meta.json", "w", encoding="utf-8") as f:
        json.dump({"chunks": chunks, "metadatas": metas}, f)
    bar.empty()
    return matrix, chunks, metas


def retrieve(terms, selected, per_book, cap):
    """Search every book, so that each one contributes its best page."""
    scores = emb @ embed(terms, "RETRIEVAL_QUERY").T
    best, extra = set(), set()
    for t in range(len(terms)):
        for name in (books if selected == ALL else [selected]):
            idx = np.where(book_of == name)[0]
            top = idx[np.argsort(scores[idx, t])[::-1][:per_book]]
            best.update(top[:1])
            extra.update(top[1:])
    rank = lambda i: -scores[i].max()
    picked = sorted(best, key=rank) + sorted(extra - best, key=rank)
    picked = sorted(picked[:max(cap, len(best))], key=rank)
    return [{"text": chunks[i], **metas[i]} for i in picked]


def ask(contents, model=FAST_MODEL, as_json=False):
    cfg = types.GenerateContentConfig(response_mime_type="application/json") if as_json else None
    text = client.models.generate_content(model=model, contents=contents, config=cfg).text or ""
    return json.loads(text) if as_json else text


@st.cache_data(show_spinner=False)
def page_image(book, page):
    path = os.path.join("books", book)
    if not os.path.exists(path):
        return None
    with fitz.open(path) as doc:
        return doc[page - 1].get_pixmap(dpi=140).tobytes("png")


def loader(slot, label):
    icons = "".join(f"<span style='animation-delay:{i * .18}s'>{x}</span>"
                    for i, x in enumerate(["🪨", "💎", "🌋", "🐚", "🦕", "🏔️", "⛏️", "🧭"]))
    slot.markdown(f"<div class='dig'>{icons}<p>{label}</p></div>", unsafe_allow_html=True)


def answer(query, depth, modes, book, strict, slot):
    deep = depth == "Deep analysis"
    model = DEEP_MODEL if deep else FAST_MODEL
    history = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in st.session_state.messages[-5:-1])

    loader(slot, "Surveying every textbook...")
    terms = [query]
    try:
        plan = ask(f"Conversation:\n{history}\nQuestion: {query}\nReturn a JSON list of "
                   f"{'3 to 5' if deep else '1 or 2'} standalone textbook search queries.", as_json=True)
        terms += [str(t) for t in plan][:5]
    except Exception:
        pass
    docs = retrieve(terms, book, 3 if deep else 2, 18 if deep else 6)
    context = "\n\n".join(f"[{d['book']}, Page {d['page']}]\n{d['text']}" for d in docs)

    rule = ("Use ONLY the excerpts. Cite [Book, Page X] after every fact. For anything missing, say "
            "'Not found in the uploaded geology books.'" if strict else
            "Prefer the excerpts and cite [Book, Page X]. Tag anything else [General Geology Knowledge].")
    style = ("Write a long, structured answer with headings. Synthesise across books and point out "
             "where they agree or disagree." if deep else
             "Give the definition or direct answer first, in under 150 words.")
    if "Compare & contrast" in modes:
        style += (" Include a Markdown comparison table (origin, texture, mineralogy, diagnostic features), "
                  "then hand-specimen and thin-section differences.")

    loader(slot, f"Reading {len(docs)} excerpts...")
    draft = ask(f"You are an expert geology tutor. {rule} {style}\nConversation:\n{history}\n"
                f"Excerpts:\n{context}\nQuestion: {query}", model)

    loader(slot, "Cross-checking the answer against the sources...")
    final = ask(f"Fact-check this draft against the excerpts. Fix wrong claims and citations. {rule} "
                f"Keep its format. Return only the corrected answer.\nExcerpts:\n{context}\nDraft:\n{draft}", model)

    ordered = sorted(docs, key=lambda d: "Fig" not in d["text"]) if "Schematic diagram" in modes else docs
    sources = list(dict.fromkeys((d["book"], d["page"]) for d in ordered))[:3]
    msg = {"role": "assistant", "content": final, "sources": sources,
           "checked": f"Searched {len({d['book'] for d in docs})} book(s), used {len(docs)} excerpts"}

    if "Schematic diagram" in modes:
        loader(slot, "Sketching your schematic...")
        try:
            images = [types.Part.from_bytes(data=img, mime_type="image/png")
                      for img in (page_image(*s) for s in sources) if img]
            svg = ask(images + [
                "Draw one clean, colourful, accurately labelled geology schematic for the topic below. "
                "If the attached textbook pages contain a relevant figure, redraw its ideas in a refined way. "
                "Use a cross-section, block diagram or process flow as suits the topic. Return only SVG with "
                "xmlns, viewBox='0 0 900 600', a white background, readable text and no overlapping labels.\n"
                f"Topic: {query}\nVerified facts:\n{final[:3000]}"], DEEP_MODEL)
            found = re.search(r"<svg.*</svg>", svg, re.DOTALL)
            msg["svg"] = found.group(0) if found else None
        except Exception as e:
            st.toast(f"Diagram could not be drawn: {e}")

    loader(slot, "Polishing the specimens...")
    want = ['"followups": 3 short follow-up question strings',
            '"location": {"name","lat","lon"} for a specific real place discussed, else null']
    if "Quiz" in modes:
        want.append('"quiz": 5 objects {"q", "options": 4 strings, "answer": index 0-3, "why"}')
    if "Flashcards" in modes:
        want.append('"cards": 8 objects {"front", "back"}')
    try:
        extra = ask(f"Using only this text, return a JSON object with {'; '.join(want)}.\n{final}", as_json=True)
        msg.update({k: extra.get(k) for k in ("followups", "location", "quiz", "cards")})
    except Exception:
        st.toast("Quiz, cards and follow-ups could not be created. Please ask again.")
    return msg


def show(idx, m):
    with st.chat_message(m["role"], avatar="🌋" if m["role"] == "assistant" else "🧭"):
        st.markdown(m["content"])
        if m["role"] == "user":
            return
        st.caption(m.get("checked", ""))
        if m.get("svg"):
            st.image(m["svg"], width="stretch")
            st.download_button("Download diagram", m["svg"], "schematic.svg", "image/svg+xml", key=f"dl{idx}")
        if m.get("cards"):
            st.subheader("Flashcards")
            st.markdown("<div class='cards'>" + "".join(
                f"<details><summary>{html.escape(str(c['front']))}</summary><p>{html.escape(str(c['back']))}</p></details>"
                for c in m["cards"]) + "</div>", unsafe_allow_html=True)
        if m.get("quiz"):
            st.subheader("Quiz")
            for n, q in enumerate(m["quiz"]):
                pick = st.radio(f"{n + 1}. {q['q']}", q["options"], index=None, key=f"q{idx}_{n}")
                if pick is not None:
                    right = q["options"][int(q["answer"])]
                    if pick == right:
                        st.success(f"Correct. {q['why']}")
                    else:
                        st.error(f"Answer: {right}. {q['why']}")
        for col, (book, page) in zip(st.columns(3), m.get("sources", [])):
            with col.expander(f"📄 {book}, p.{page}"):
                img = page_image(book, page)
                if img:
                    st.image(img, width="stretch")
                else:
                    st.caption("PDF not found in books/.")
        loc = m.get("location")
        if loc and loc.get("lat") is not None and loc.get("lon") is not None:
            with st.expander(f"🗺️ {loc['name']}"):
                st.map(pd.DataFrame({"lat": [loc["lat"]], "lon": [loc["lon"]]}), zoom=5)
        if idx == len(st.session_state.messages) - 1:
            for n, f in enumerate(m.get("followups") or []):
                if st.button(f, key=f"f{idx}_{n}"):
                    st.session_state.pending_prompt = f
                    st.rerun()


emb, chunks, metas = build_knowledge_base()
if not chunks:
    st.warning("No searchable PDFs found. Add them to the books/ folder.")
    st.stop()
book_of = np.array([m["book"] for m in metas])
books = sorted(set(book_of.tolist()))

with st.sidebar:
    st.title("🪨 BhuAI")
    strict = st.radio("Knowledge source", ["Strict textbook only", "Textbook + general geology"]).startswith("Strict")
    selected_book = st.selectbox("Book", [ALL] + books)
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

st.markdown("<div class='hero'>BhuAI, read the Earth</div><div class='strata'></div>", unsafe_allow_html=True)

bottom = getattr(st, "bottom", None) or st._bottom
with bottom:
    depth = st.segmented_control("Answer depth", ["Quick answer", "Deep analysis"],
                                 default="Quick answer", label_visibility="collapsed") or "Quick answer"
    modes = st.pills("Study tools", ["Compare & contrast", "Schematic diagram", "Quiz", "Flashcards"],
                     selection_mode="multi", label_visibility="collapsed")
    typed = st.chat_input("Ask about a rock, mineral, fossil or structure...")

for i, message in enumerate(st.session_state.messages):
    show(i, message)

query = st.session_state.pending_prompt or typed
st.session_state.pending_prompt = None
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    show(len(st.session_state.messages) - 1, st.session_state.messages[-1])
    with st.chat_message("assistant", avatar="🌋"):
        slot = st.empty()
        try:
            reply = answer(query, depth, modes, selected_book, strict, slot)
        except Exception as e:
            slot.error(f"Could not answer: {e}")
            st.stop()
    st.session_state.messages.append(reply)
    st.rerun()
