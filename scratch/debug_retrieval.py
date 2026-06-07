import sys
import os
import re
import numpy as np

# Import the local utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils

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

def tokenize(text: str):
    raw = TOKEN_RE.findall(text.lower())
    return [t for t in raw if t not in STOP_WORDS]

def test_new_retrieval(query: str, top_k=3):
    # Load original chunks
    chunks, vocab, matrix, idf = utils.load_index()
    
    # We must build a new vocab, idf, and matrix using our new tokenizer!
    # Otherwise the dimensions and indices won't match!
    # Let's rebuild them on the fly for debugging
    new_vocab = {}
    for chunk in chunks:
        for t in tokenize(chunk):
            if t not in new_vocab:
                new_vocab[t] = len(new_vocab)
                
    doc_count = len(chunks)
    term_doc_freq = np.zeros(len(new_vocab), dtype=np.float32)
    rows = []
    for chunk in chunks:
        row = np.zeros(len(new_vocab), dtype=np.float32)
        tokens = tokenize(chunk)
        for t in tokens:
            if t in new_vocab:
                row[new_vocab[t]] += 1.0
        rows.append(row)
        term_doc_freq += (row > 0).astype(np.float32)
        
    new_idf = np.log1p(doc_count / (1.0 + term_doc_freq))
    new_matrix = np.vstack(rows)
    new_matrix *= new_idf
    norms = np.linalg.norm(new_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    new_matrix = new_matrix / norms
    
    # Encode query
    query_vector = np.zeros(len(new_vocab), dtype=np.float32)
    query_tokens = tokenize(query)
    for t in query_tokens:
        if t in new_vocab:
            query_vector[new_vocab[t]] += 1.0
    query_vector *= new_idf
    q_norm = np.linalg.norm(query_vector)
    if q_norm > 0:
        query_vector /= q_norm
        
    scores = new_matrix.dot(query_vector.T)
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    print("Query:", query)
    print("New Tokens:", query_tokens)
    print("Top Retrieved Chunks:")
    for rank, idx in enumerate(top_indices, 1):
        print(f"  Rank {rank} | Score: {scores[idx]:.4f} | Index {idx}: {chunks[idx]}")
    print("-" * 50)

if __name__ == "__main__":
    test_new_retrieval("請比較 BZH、BYH、BXH 的 GPU、VRAM 和 TGP 差異", top_k=5)
    print("\n" + "="*80 + "\n")
    test_new_retrieval("What are the CPU and display specifications of the laptop?", top_k=3)
