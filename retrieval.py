"""Source-pack retrieval: chunk + embed the curated sources once, then cosine top-k search."""
import json
import os

import numpy as np

import config as C
import nexus

INDEX_DIR = os.path.join(C.SOURCE_DIR, "index")


def load_sources():
    with open(os.path.join(C.SOURCE_DIR, "sources.json"), encoding="utf-8") as f:
        return {s["id"]: s for s in json.load(f)}


def chunk_text(text, size=None, overlap=None):
    size = size or C.LIMITS["chunk_words"]
    overlap = overlap or C.LIMITS["chunk_overlap"]
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += size - overlap
    return chunks


def build_index():
    sources = load_sources()
    chunks = []
    for sid, s in sources.items():
        with open(os.path.join(C.SOURCE_DIR, "docs", s["file"]), encoding="utf-8") as f:
            for n, ch in enumerate(chunk_text(f.read())):
                chunks.append({"source_id": sid, "chunk_id": f"{sid}#{n}", "text": ch})
    vecs = []
    for i in range(0, len(chunks), 32):
        vecs += nexus.embed([c["text"] for c in chunks[i:i + 32]], op="embed_index")
    os.makedirs(INDEX_DIR, exist_ok=True)
    np.save(os.path.join(INDEX_DIR, "embeddings.npy"), np.array(vecs, dtype=np.float32))
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    return len(chunks)


class Index:
    def __init__(self):
        self.vecs = np.load(os.path.join(INDEX_DIR, "embeddings.npy"))
        self.vecs /= np.linalg.norm(self.vecs, axis=1, keepdims=True) + 1e-9
        with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query_vec, k=None):
        k = k or C.LIMITS["top_k"]
        q = np.asarray(query_vec, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        sims = self.vecs @ q
        top = np.argsort(-sims)[:k]
        return [dict(self.chunks[i], sim=float(sims[i])) for i in top]


_INDEX = {}


def get_index():
    if "i" not in _INDEX:
        if not os.path.exists(os.path.join(INDEX_DIR, "embeddings.npy")):
            build_index()
        _INDEX["i"] = Index()
    return _INDEX["i"]


def reset_index():
    _INDEX.clear()
