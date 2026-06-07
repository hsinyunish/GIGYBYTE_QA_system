import json
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]", flags=re.UNICODE)

STOP_WORDS = {
    # English stop words
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "from", "up", "down", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now", "what", "which", "who",
    "whom", "this", "that", "these", "those", "laptop", "pc",
    # Chinese stop words
    "的", "和", "與", "是", "在", "有", "及", "等", "個", "之", "請", "比較", "差異", "什麼", "哪些", "了", "也", "且"
}


def tokenize(text: str) -> List[str]:
    raw_tokens = TOKEN_RE.findall(text.lower())
    return [t for t in raw_tokens if t not in STOP_WORDS]


def cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)
    return matrix.dot(vector.T).squeeze(1)


def load_index():
    index_path = DATA_DIR / "index.npz"
    if not index_path.exists():
        raise FileNotFoundError("Index not found. Run scripts/build_index.py first.")
    obj = np.load(index_path, allow_pickle=True)
    matrix = obj["matrix"]
    idf = obj["idf"]
    vocab = json.loads(obj["vocab_json"].item())
    chunks = json.loads((DATA_DIR / "chunks.json").read_text(encoding="utf-8"))
    return chunks, vocab, matrix, idf


def encode_query(query: str, vocab: dict, idf: np.ndarray) -> np.ndarray:
    vector = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(query):
        if token in vocab:
            vector[vocab[token]] += 1.0
    vector *= idf
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def retrieve(query: str, top_k: int = 3):
    chunks, vocab, matrix, idf = load_index()
    query_vector = encode_query(query, vocab, idf)
    scores = cosine_similarity(matrix, query_vector)
    top_indices = list(np.argsort(scores)[-top_k:][::-1])
    return [chunks[i] for i in top_indices], [float(scores[i]) for i in top_indices]
