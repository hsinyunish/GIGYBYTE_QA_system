import json
import math
import re
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
KNOWLEDGE_PATH = DATA_DIR / "knowledge.txt"
INDEX_PATH = DATA_DIR / "index.npz"
CHUNKS_PATH = DATA_DIR / "chunks.json"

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
    "的", "和", "與", "是", "在", "有", "及", "等", "個", "之", "請", "比較", "差異", "什麼", "檔案", "哪些", "了", "也", "且"
}


def load_knowledge_text():
    return KNOWLEDGE_PATH.read_text(encoding="utf-8").strip()


def tokenize(text: str):
    raw_tokens = TOKEN_RE.findall(text.lower())
    return [t for t in raw_tokens if t not in STOP_WORDS]


CHINESE_LABELS = {
    "gpu": "獨立顯示卡 (GPU)",
    "vram": "顯示記憶體 (VRAM)",
    "max_tgp": "最高顯示卡功耗 (Max TGP)",
    "ai_boost": "AI Boost 頻率",
    "positioning": "產品定位",
    "operating_system": "作業系統",
    "cpu": "處理器 (CPU)",
    "display": "螢幕規格",
    "display_features": "螢幕支援與認證技術",
    "memory": "記憶體規格",
    "storage": "儲存插槽",
    "max_storage": "最大儲存容量",
    "keyboard": "鍵盤規格",
    "ports": "連接埠孔位",
    "audio": "音效系統",
    "connectivity": "無線與網路連接",
    "webcam": "視訊鏡頭",
    "security": "安全防護功能",
    "battery": "電池規格",
    "adapter": "變壓器規格",
    "dimensions": "機身尺寸",
    "weight": "重量",
    "color": "外觀顏色"
}

ENGLISH_LABELS = {
    "gpu": "Graphics Card (GPU)",
    "vram": "Video Memory (VRAM)",
    "max_tgp": "Maximum Graphics Power (Max TGP)",
    "ai_boost": "AI Boost Frequency",
    "positioning": "Product Positioning",
    "operating_system": "Operating System",
    "cpu": "Processor (CPU)",
    "display": "Display Specifications",
    "display_features": "Display Features & Certifications",
    "memory": "Memory",
    "storage": "Storage Expansion Slots",
    "max_storage": "Maximum Supported Storage",
    "keyboard": "Keyboard",
    "ports": "I/O Ports",
    "audio": "Audio System",
    "connectivity": "Network & Connectivity",
    "webcam": "Webcam",
    "security": "Security Features",
    "battery": "Battery",
    "adapter": "Power Adapter",
    "dimensions": "Dimensions",
    "weight": "Weight",
    "color": "Color Option"
}


def load_specs_chunks():
    specs_path = DATA_DIR / "specs.json"
    if not specs_path.exists():
        print(f"[build_index] Specs file not found at {specs_path}")
        return []
    
    with open(specs_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    chunks = []
    prod_name = data.get("product_name", "AORUS MASTER 16 AM6H")
    
    # 1. Parse variants
    variants = data.get("variants", {})
    for var_key, var_val in variants.items():
        model_name = var_val.get("model_name", f"{prod_name}-{var_key}")
        gpu = var_val.get("gpu", "")
        vram = var_val.get("vram", "")
        max_tgp = var_val.get("max_tgp", "")
        ai_boost = var_val.get("ai_boost", "")
        
        # English variant consolidated chunk
        en_chunk = f"Specifications for variant {var_key} ({model_name}): "
        en_chunk += f"Graphics Card (GPU) is {gpu}; "
        en_chunk += f"Video Memory (VRAM) is {vram}; "
        en_chunk += f"Maximum Graphics Power (Max TGP) is {max_tgp}; "
        en_chunk += f"AI Boost Frequency is {ai_boost}."
        chunks.append(en_chunk)
        
        # Chinese variant consolidated chunk
        zh_chunk = f"{model_name} (規格型號 {var_key}) 的詳細規格："
        zh_chunk += f"獨立顯示卡 (GPU) 為 {gpu}；"
        zh_chunk += f"顯示記憶體 (VRAM) 為 {vram}；"
        zh_chunk += f"最高顯示卡功耗 (Max TGP) 為 {max_tgp}；"
        zh_chunk += f"AI Boost 頻率為 {ai_boost}。"
        chunks.append(zh_chunk)
            
    # 2. Parse shared specifications
    shared = data.get("shared", {})
    for key, val in shared.items():
        zh_label = CHINESE_LABELS.get(key, key)
        en_label = ENGLISH_LABELS.get(key, key)
        
        # Handle list vs dict vs string values
        if isinstance(val, list):
            val_str_en = ", ".join(val)
            val_str_zh = "、".join(val)
            chunks.append(f"The {en_label} of {prod_name} (shared across all models) include: {val_str_en}.")
            chunks.append(f"{prod_name} 的 {zh_label}（所有型號共享）包含：{val_str_zh}。")
        elif isinstance(val, dict):
            # E.g. ports: left, right
            for sub_key, sub_val in val.items():
                sub_val_str_en = ", ".join(sub_val)
                sub_val_str_zh = "、".join(sub_val)
                chunks.append(f"The {sub_key} side {en_label} of {prod_name} (shared across all models) are: {sub_val_str_en}.")
                chunks.append(f"{prod_name} 的 {sub_key}側 {zh_label}（所有型號共享）包含：{sub_val_str_zh}。")
        else:
            chunks.append(f"The {en_label} of {prod_name} (shared across all models) is {val}.")
            chunks.append(f"{prod_name} 的 {zh_label}（所有型號共享）是 {val}。")
            
    return chunks


def chunk_text(text: str, max_words: int = 80):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for paragraph in paragraphs:
        words = tokenize(paragraph)
        if len(words) <= max_words:
            chunks.append(paragraph)
            continue

        current = []
        current_len = 0
        for token in words:
            current.append(token)
            current_len += 1
            if current_len >= max_words:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
        if current:
            chunks.append(" ".join(current))

    return chunks


def build_vocab(chunks):
    vocab = {}
    for text in chunks:
        for token in set(tokenize(text)):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def compute_tfidf(chunks, vocab):
    doc_count = len(chunks)
    term_doc_freq = np.zeros(len(vocab), dtype=np.float32)
    rows = []
    for text in chunks:
        token_counts = {}
        tokens = tokenize(text)
        for token in tokens:
            if token in vocab:
                token_counts[token] = token_counts.get(token, 0) + 1
        row = np.zeros(len(vocab), dtype=np.float32)
        for token, count in token_counts.items():
            index = vocab[token]
            row[index] = count
        rows.append(row)
        term_doc_freq += (row > 0).astype(np.float32)

    idf = np.log1p(doc_count / (1.0 + term_doc_freq))
    matrix = np.vstack(rows)
    matrix *= idf

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms
    return matrix, idf


def encode_query(query, vocab, idf):
    vector = np.zeros(len(vocab), dtype=np.float32)
    tokens = tokenize(query)
    for token in tokens:
        if token in vocab:
            vector[vocab[token]] += 1.0
    vector *= idf
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def save_index(chunks, vocab, matrix, idf):
    np.savez_compressed(INDEX_PATH, matrix=matrix, idf=idf, vocab_json=json.dumps(vocab))
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    print("[build_index] Loading knowledge text...")
    text = load_knowledge_text()
    print("[build_index] Chunking text...")
    chunks = chunk_text(text, max_words=80)
    print(f"[build_index] Created {len(chunks)} text chunks.")
    
    print("[build_index] Loading structured specifications...")
    spec_chunks = load_specs_chunks()
    print(f"[build_index] Generated {len(spec_chunks)} structured spec chunks.")
    chunks.extend(spec_chunks)
    
    print(f"[build_index] Created {len(chunks)} total chunks.")
    vocab = build_vocab(chunks)
    print(f"[build_index] Vocabulary size: {len(vocab)}")
    matrix, idf = compute_tfidf(chunks, vocab)
    print("[build_index] Saving index files...")
    save_index(chunks, vocab, matrix, idf)
    print(f"[build_index] Index saved to {INDEX_PATH}")


if __name__ == "__main__":
    main()
