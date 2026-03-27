import json
import faiss
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

from youtube_transcript_api import YouTubeTranscriptApi
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------------- CONFIG ---------------- #
VIDEOS = {
    "nn":       {"id": "aircAruvnKk", "title": "3Blue1Brown — But what is a Neural Network?"},
    "transformer": {"id": "wjZofJX0v4M", "title": "3Blue1Brown — Transformers, the tech behind LLMs"},
    "dl_hindi": {"id": "fHF22Wxuyw4", "title": "CampusX — What is Deep Learning? (Hindi)"},
    "ml_dl":    {"id": "C6YtPJxNULA", "title": "CodeWithHarry — All About ML & Deep Learning (Hindi)"},
}

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please set it in your .env file.")
# ---------------------------------------- #

os.makedirs("data", exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# -------- HELPERS -------- #
def seconds_to_timestamp(seconds: float) -> str:
    """Convert float seconds → 'HH:MM:SS' or 'MM:SS' string."""
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def youtube_url(video_key: str, start_seconds: float) -> str:
    """Return a timestamped YouTube URL for a video key and start time."""
    vid_id = VIDEOS[video_key]["id"]
    t = int(start_seconds)
    return f"https://www.youtube.com/watch?v={vid_id}&t={t}s"


# -------- STEP 1: GET TRANSCRIPTS -------- #
def fetch_transcripts():
    """
    Fetch raw transcripts and store each snippet with its start time
    so we can trace any chunk back to an exact moment in the video.
    """
    data = {}
    api = YouTubeTranscriptApi()

    for name, meta in VIDEOS.items():
        vid = meta["id"]
        print(f"Fetching '{name}' ({meta['title']})...")
        try:
            transcript = api.fetch(vid, languages=["en", "hi"])
            # Store list of {text, start, duration} dicts
            data[name] = [
                {"text": t.text, "start": t.start, "duration": t.duration}
                for t in transcript
            ]
        except Exception as e:
            print(f"  ❌ Error: {e}")
            data[name] = []

    with open("data/transcripts.json", "w") as f:
        json.dump(data, f, indent=2)
    print("✅ Transcripts saved.")


# -------- STEP 2: CHUNK TEXT -------- #
def chunk_text_with_timestamps(snippets: list, size: int = 200):
    """
    Group transcript snippets into word-level chunks of ~`size` words.
    Each chunk records:
      - text        : the combined text
      - start       : timestamp (seconds) of the first snippet in the chunk
      - end         : timestamp (seconds) of the last snippet in the chunk
    """
    chunks = []
    current_words = []
    current_start = None
    current_end = None

    for snippet in snippets:
        words = snippet["text"].split()
        if current_start is None:
            current_start = snippet["start"]

        current_words.extend(words)
        current_end = snippet["start"] + snippet.get("duration", 0)

        if len(current_words) >= size:
            chunks.append({
                "text":  " ".join(current_words),
                "start": current_start,
                "end":   current_end,
            })
            current_words = []
            current_start = None
            current_end   = None

    # flush the last partial chunk
    if current_words:
        chunks.append({
            "text":  " ".join(current_words),
            "start": current_start or 0,
            "end":   current_end   or 0,
        })

    return chunks


def create_chunks():
    with open("data/transcripts.json") as f:
        data = json.load(f)

    all_chunks = []

    for source, snippets in data.items():
        if not snippets:
            continue
        parts = chunk_text_with_timestamps(snippets, size=200)
        for p in parts:
            all_chunks.append({
                "text":       p["text"],
                "source":     source,
                "start":      p["start"],
                "end":        p["end"],
                "timestamp":  seconds_to_timestamp(p["start"]),
                "url":        youtube_url(source, p["start"]),
                "video_title": VIDEOS[source]["title"],
            })

    with open("data/chunks.json", "w") as f:
        json.dump(all_chunks, f, indent=2)
    print(f"✅ {len(all_chunks)} chunks saved.")


# -------- STEP 3: EMBEDDINGS -------- #
def create_index():
    with open("data/chunks.json") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "data/index.faiss")
    print(f"✅ FAISS index built with {len(chunks)} vectors.")


# -------- STEP 4: RETRIEVE -------- #
_index_cache  = None
_chunks_cache = None

def _load_index_and_chunks():
    global _index_cache, _chunks_cache
    if _index_cache is None:
        if not os.path.exists("data/index.faiss"):
            raise FileNotFoundError(
                "FAISS index not found. Run `python rag_pipeline.py` first to build the index."
            )
        _index_cache = faiss.read_index("data/index.faiss")
    if _chunks_cache is None:
        if not os.path.exists("data/chunks.json"):
            raise FileNotFoundError(
                "chunks.json not found. Run `python rag_pipeline.py` first."
            )
        with open("data/chunks.json") as f:
            _chunks_cache = json.load(f)


def retrieve(query: str, k: int = 3) -> list:
    _load_index_and_chunks()
    q_emb = model.encode([query]).astype("float32")
    D, I  = _index_cache.search(q_emb, k)
    return [_chunks_cache[i] for i in I[0] if i < len(_chunks_cache)]


# -------- STEP 5: GENERATE -------- #
def generate_answer(query: str):
    results = retrieve(query)

    if not results:
        return "No relevant context found.", []

    context = " ".join([r["text"] for r in results])

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer ONLY from the given context. "
                    "If the answer is not present, say 'Not found in context'."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
    )

    return response.choices[0].message.content, results


def format_sources(sources: list) -> str:
    """Pretty-print source chunks with video title + clickable timestamp URL."""
    lines = []
    for i, s in enumerate(sources, 1):
        lines.append(
            f"  [{i}] {s.get('video_title', s['source'])}  "
            f"@ {s.get('timestamp', '??')}  →  {s.get('url', '')}"
        )
    return "\n".join(lines)


# -------- RUN PIPELINE -------- #
if __name__ == "__main__":
    fetch_transcripts()
    create_chunks()
    create_index()

    print("\n✅ System Ready — type 'quit' to exit.\n")

    while True:
        q = input("Ask: ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if not q:
            continue

        ans, src = generate_answer(q)
        print(f"\nAnswer:\n{ans}")
        print(f"\nSources:\n{format_sources(src)}\n")
        print("-" * 60)