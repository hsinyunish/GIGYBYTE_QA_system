import os
import sys

# Set HF cache home inside the workspace before importing huggingface_hub
workspace_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hf_cache_dir = os.path.join(workspace_dir, ".hf_cache")
os.makedirs(hf_cache_dir, exist_ok=True)
os.environ["HF_HOME"] = hf_cache_dir
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
from huggingface_hub import hf_hub_download

def main():
    parser = argparse.ArgumentParser(description="Download GGUF model from Hugging Face.")
    parser.add_argument("--repo", default="Qwen/Qwen2.5-3B-Instruct-GGUF", help="Hugging Face repo ID")
    parser.add_argument("--file", default="qwen2.5-3b-instruct-q4_k_m.gguf", help="GGUF model file name")
    parser.add_argument("--dir", default="models", help="Local directory to save the model")
    args = parser.parse_args()

    os.makedirs(args.dir, exist_ok=True)
    print(f"Downloading {args.file} from {args.repo} to {args.dir}...")
    
    path = hf_hub_download(
        repo_id=args.repo,
        filename=args.file,
        local_dir=args.dir
    )
    print(f"Model downloaded successfully: {path}")

if __name__ == "__main__":
    main()
