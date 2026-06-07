import argparse
import re
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from llama_cpp import Llama
from utils import retrieve

CONSOLE = Console()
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
    assembled = []
    for idx, chunk in enumerate(chunks):
        assembled.append(f"[source {idx+1} | score={scores[idx]:.3f}] {chunk}")
    return "\n\n".join(assembled)


def create_model(model_path: str):
    return Llama(model_path=model_path, n_ctx=2048, n_threads=4, n_gpu_layers=-1)


def stream_answer(model: Llama, prompt: str, max_tokens: int = 256):
    try:
        for event in model.create_completion(prompt=prompt, max_tokens=max_tokens, temperature=0.2, stream=True):
            choice = event.get("choices", [None])[0]
            if choice is None:
                continue
            text = choice.get("text")
            if text:
                yield text
    except TypeError:
        # Fallback for llama_cpp versions that do not support stream=True
        result = model.create_completion(prompt=prompt, max_tokens=max_tokens, temperature=0.2)
        text = result.get("choices", [])[0].get("text", "")
        yield text


def answer_query(model_or_path, question: str, top_k: int = 5):
    chunks, scores = retrieve(question, top_k=top_k)
    context = assemble_context(chunks, scores)
    language = detect_language(question)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question, language=language)
    
    if isinstance(model_or_path, str):
        model = create_model(model_or_path)
    else:
        model = model_or_path

    CONSOLE.print(Markdown(f"### Retrieved Context (top {top_k})"))
    for idx, chunk in enumerate(chunks):
        CONSOLE.print(f"[{idx+1}] {chunk}\n")

    CONSOLE.print(Markdown("### Answer (streaming)"))
    first = True
    for token in stream_answer(model, prompt):
        if first:
            print(token, end="", flush=True)
            first = False
        else:
            print(token, end="", flush=True)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG QA for GIGABYTE AORUS MASTER 16 AM6H")
    parser.add_argument("--model", required=True, help="Path to llama.cpp GGUF model")
    parser.add_argument("--query", help="One-shot query")
    parser.add_argument("--topk", type=int, default=5, help="Number of retrieved chunks")
    args = parser.parse_args()

    try:
        if args.query:
            answer_query(args.model, args.query, top_k=args.topk)
        else:
            CONSOLE.print("[bold yellow]Loading model...[/]")
            model = create_model(args.model)
            CONSOLE.print("[bold green]Interactive RAG QA. Type your question and press Enter. (Type 'exit' to quit)[/]")
            while True:
                try:
                    question = input("Question> ").strip()
                except EOFError:
                    break
                if not question:
                    continue
                if question.lower() in ["exit", "quit"]:
                    break
                answer_query(model, question, top_k=args.topk)
    except FileNotFoundError as error:
        CONSOLE.print(f"[red]Error:[/] {error}")
        CONSOLE.print("[yellow]Run `uv run python scripts/build_index.py` first to generate the retrieval index.[/]")
