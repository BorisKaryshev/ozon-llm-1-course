"""Скачать данные и один раз закешировать настоящую pretrained GPT-2."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-hf", action="store_true", help="Закешировать GPT-2 (~550 MB)")
    args = parser.parse_args()
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    with urlopen(CORPUS_URL, timeout=120) as response:
        raw = response.read()
    text = raw.decode("utf-8")
    # Целый исходный корпус: обучение идет на случайных окнах, размер файла ~1 MB.
    (data_dir / "tinyshakespeare.txt").write_text(text, encoding="utf-8")
    metadata = {
        "source": CORPUS_URL,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "characters": len(text),
        "description": "Shakespeare text from Karpathy's char-rnn / tinyshakespeare dataset",
        "split": "First 90% of character stream: train; final 10%: validation; split before windows",
    }
    (data_dir / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Corpus: {len(text):,} characters, sha256={metadata['source_sha256']}", flush=True)
    if args.with_hf:
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id = "openai-community/gpt2"
        revision = model_info(model_id).sha
        destination = ROOT / ".cache" / "gpt2"
        destination.parent.mkdir(parents=True, exist_ok=True)
        cache = ROOT / ".cache" / "hub"
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, cache_dir=cache, use_safetensors=True
        )
        tokenizer.save_pretrained(destination)
        model.save_pretrained(destination)
        (ROOT / "artifacts" / "hf_revision.json").write_text(
            json.dumps({"model_id": model_id, "revision": revision}, indent=2), encoding="utf-8"
        )
        print(f"Cached {model_id} @ {revision} in {destination}", flush=True)


if __name__ == "__main__":
    main()
