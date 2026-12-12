"""Download Belebele (en, ru, kk) and the four Qwen2.5 models from their official Hugging Face repos.

Only safetensors weights, configs and tokenizer files are fetched (no pickled code).
"""
from huggingface_hub import hf_hub_download, snapshot_download

LANGS = ["eng_Latn", "rus_Cyrl", "kaz_Cyrl"]
MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct",
          "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]

if __name__ == "__main__":
    for l in LANGS:
        hf_hub_download("facebook/belebele", f"data/{l}.jsonl", repo_type="dataset",
                        local_dir="data/belebele")
    for m in MODELS:
        snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt"],
                          local_dir=f"models/{m.split('/')[1]}")
