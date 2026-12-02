"""Download pinned public evaluation assets (no remote Python code)."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_CACHE = Path(".cache/model-eval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    assets = [(f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}",
               args.cache / "model" / name)
              for name in ("config.json", "generation_config.json", "tokenizer.json",
                           "tokenizer_config.json", "special_tokens_map.json", "model.safetensors")]
    assets.append((f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/{DATASET_FILE}",
                   args.cache / "test.parquet"))
    records = []
    for url, target in assets:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            temporary = target.with_suffix(target.suffix + ".part")
            subprocess.run(["curl", "-fL", "--retry", "2", "--connect-timeout", "15",
                            "--max-time", "600", url, "-o", str(temporary)], check=True)
            temporary.replace(target)
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        records.append({"path": str(target.relative_to(args.cache)), "url": url,
                        "bytes": target.stat().st_size, "sha256": digest.hexdigest()})
        print(f"Ready: {target} ({target.stat().st_size:,} bytes)", flush=True)
    (args.cache / "assets.json").write_text(json.dumps({
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "dataset_config": "wikitext-2-raw-v1", "split": "test", "assets": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
