import argparse
import re
import time
from pathlib import Path

from llama_cpp import Llama
from utils import retrieve

BASE = Path(__file__).resolve().parent
PROMPT_TEMPLATE = """You are a product specialist for the GIGABYTE AORUS MASTER 16 AM6H laptop.
Use only the provided specification facts to answer the user's question precisely.
If the context does not contain the answer, state that you do not know based on the provided context; do not extrapolate or hallucinate.

Context:
{context}

Question:
{question}

Answer in {language}.
"""


def detect_language(text: str) -> str:
    return "Traditional Chinese" if re.search(r"[\u4e00-\u9fff]", text) else "English"


def assemble_context(chunks, scores):
    return "\n\n".join([f"[source {i+1} | score={scores[i]:.3f}] {chunks[i]}" for i in range(len(chunks))])


def create_model(model_path: str):
    return Llama(model_path=model_path, n_ctx=2048, n_threads=4, n_gpu_layers=-1)


def measure_generation(model, prompt: str, max_tokens: int = 256):
    start_time = time.perf_counter()
    first_token_time = None
    generated = []
    for event in model.create_completion(prompt=prompt, max_tokens=max_tokens, temperature=0.2, stream=True):
        choice = event.get("choices", [None])[0]
        if choice is None:
            continue
        text = choice.get("text")
        if text:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            generated.append(text)
    end_time = time.perf_counter()
    response = "".join(generated)
    generation_time = (end_time - (first_token_time or end_time)) if first_token_time else 0.0
    total_time = end_time - start_time
    
    # Calculate exact token count using model's tokenizer
    try:
        token_count = len(model.tokenize(response.encode('utf-8'), add_bos=False))
    except Exception:
        token_count = len(response.split()) if detect_language(response) == "English" else len(response)
    
    token_count = max(token_count, 1)
    tps = token_count / generation_time if generation_time > 0 else 0.0
    ttft = (first_token_time - start_time) if first_token_time else total_time
    return ttft, tps, total_time, response


def main():
    parser = argparse.ArgumentParser(description="Benchmark RAG TTFT and TPS")
    parser.add_argument("--model", required=True, help="Path to llama.cpp GGUF model")
    parser.add_argument("--topk", type=int, default=5, help="Number of retrieved chunks")
    args = parser.parse_args()

    queries = [
        "What are the CPU and display specifications of the laptop?",
        "AORUS MASTER 16 AM6H-BYH 的 GPU 和 VRAM 是什麼？",
        "請比較 BZH、BYH、BXH 的 GPU、VRAM 和 TGP 差異",
        "What is the battery and adapter specification?"
    ]

    print(f"[bench] Loading model: {args.model}")
    model = create_model(args.model)
    print("[bench] Running benchmark queries...")

    results = []

    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] Query: {query}")
        
        # 1. Retrieve
        retrieve_start = time.perf_counter()
        chunks, scores = retrieve(query, top_k=args.topk)
        retrieve_end = time.perf_counter()
        retrieval_time = retrieve_end - retrieve_start
        
        # 2. Assemble prompt
        context = assemble_context(chunks, scores)
        language = detect_language(query)
        prompt = PROMPT_TEMPLATE.format(context=context, question=query, language=language)
        
        # 3. Generate
        ttft, tps, total_time, response = measure_generation(model, prompt)
        
        results.append({
            "query": query,
            "retrieval_time": retrieval_time,
            "ttft": ttft,
            "tps": tps,
            "total_time": total_time,
            "response": response.strip()
        })
        
        print(f"  Retrieval: {retrieval_time:.4f}s | TTFT: {ttft:.4f}s | TPS: {tps:.2f} | Total: {total_time:.4f}s")
        print(f"  Response: {response.strip()[:150]}...")

    # Print markdown summary table
    print("\n" + "="*45)
    print("             BENCHMARK SUMMARY")
    print("="*45)
    print("| No. | Query | Retrieval (s) | TTFT (s) | TPS | Total Gen (s) |")
    print("|---|---|---|---|---|---|")
    for idx, res in enumerate(results, 1):
        q_text = res["query"]
        if len(q_text) > 30:
            q_text = q_text[:27] + "..."
        print(f"| {idx} | {q_text} | {res['retrieval_time']:.4f} | {res['ttft']:.4f} | {res['tps']:.2f} | {res['total_time']:.4f} |")
    print("="*45)


if __name__ == "__main__":
    main()
