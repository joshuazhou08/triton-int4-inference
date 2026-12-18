"""The checkpoint, token stream, and measurement rules shared by both GPUs."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter


MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "smol": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
}
PROTOCOL = {
    "prompt_lengths": [512, 4096],
    "new_tokens": 64,
    "prefill_chunk": 1024,
    "quality_chunk": 128,
    "quality_targets": 4096,
    "warmups": 1,
    "trials": 3,
    "activation_dtype": "bfloat16",
    "kv_dtype": "bfloat16",
    "batch": 1,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def case_id(protocol, case):
    record = json.dumps([protocol, case], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(record.encode()).hexdigest()


def read_bundle(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema") != 1 or manifest["protocol"] != PROTOCOL:
        raise ValueError("unsupported bundle schema or protocol")
    for name, case in manifest["models"].items():
        if (case["checkpoint"], case["revision"]) != MODELS.get(name):
            raise ValueError(f"unexpected checkpoint or revision for {name}")
        if len(case["tokens"]) != PROTOCOL["quality_targets"] + 1:
            raise ValueError(f"unexpected quality token count for {name}")
        for recipe, variant in case["variants"].items():
            filename = variant["file"]
            if filename != f"{name}-{recipe}.safetensors":
                raise ValueError(f"unexpected artifact name for {name}/{recipe}")
            if sha256(directory / filename) != variant["sha256"]:
                raise ValueError(f"artifact hash mismatch for {name}/{recipe}")
    return manifest


def quality(engine, tokens, chunk):
    cache = engine.cache()
    losses = []
    for begin in range(0, len(tokens) - 1, chunk):
        end = min(begin + chunk, len(tokens) - 1)
        losses.append(engine.nll(tokens[begin:end], tokens[begin + 1:end + 1], cache))
    per_token = math.fsum(losses) / (len(tokens) - 1)
    return {"targets": len(tokens) - 1, "mean_nll": per_token, "perplexity": math.exp(per_token)}


def generation(engine, prompt, chunk, new_tokens):
    cache = engine.cache()
    engine.synchronize()
    start = perf_counter()
    for begin in range(0, len(prompt) - 1, chunk):
        engine.prefill(prompt[begin:min(begin + chunk, len(prompt) - 1)], cache)
    token = engine.next_token(prompt[-1:], cache)
    first = perf_counter()
    for _ in range(new_tokens - 1):
        token = engine.next_token(token, cache)
    finish = perf_counter()
    return {
        "ttft_ms": 1000 * (first - start),
        "decode_tok_s": (new_tokens - 1) / (finish - first),
    }


def time_generation(engine, prompt, protocol):
    warmups = protocol["warmups"]
    count = protocol["trials"]
    samples = [
        generation(engine, prompt, protocol["prefill_chunk"], protocol["new_tokens"])
        for _ in range(warmups + count)
    ][warmups:]
    return {"trials": samples, **{key: median(row[key] for row in samples) for key in samples[0]}}
