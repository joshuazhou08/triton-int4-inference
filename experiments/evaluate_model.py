"""Evaluate FP16, decoded custom INT4, and packed Triton on a real language model.

Run fetch_model_data first. Uses local safetensors and tokenizer assets only.
Perplexity is scored with overlapping windows, counting each target once.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.fetch_model_data import DEFAULT_CACHE
from quantization.linear_module import replace_transformer_linears

ROOT = Path(__file__).resolve().parents[1]


def score_windows(length, context, stride):
    """Yield (begin, end, first_target); every position 1..length-1 once."""
    if not 0 < stride < context:
        raise ValueError("Require 0 < stride < context")
    previous_end = 1
    for begin in range(0, length, stride):
        end = min(begin + context, length)
        first = max(previous_end, begin + 1)
        if first < end:
            yield begin, end, first
        previous_end = end
        if end == length:
            break


def tensor_payload(model):
    # Count tied parameter/buffer storage once, including packed buffers.
    seen = {}
    for tensor in list(model.parameters()) + list(model.buffers()):
        storage = tensor.untyped_storage()
        seen[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(seen.values())


def summarize(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "samples": values}


@torch.inference_mode()
def quality(model, tokens, context, stride, baseline=None, decoded=None):
    nlls, predictions, windows = [], [], []
    total_squared_error, total_reference_squared = 0.0, 0.0
    logit_samples = []
    started = time.perf_counter()
    for index, (begin, end, first) in enumerate(score_windows(tokens.numel(), context, stride)):
        inputs = tokens[begin:end].unsqueeze(0).cuda()
        output = model(inputs, use_cache=False)
        logits = output.logits[0, first - begin - 1:end - begin - 1].float()
        targets = tokens[first:end].cuda()
        values = F.cross_entropy(logits, targets, reduction="none")
        if not torch.isfinite(values).all():
            raise RuntimeError("Non-finite evaluation loss")
        pred = logits.argmax(dim=-1).cpu()
        loss = values.cpu()
        nlls.append(loss)
        predictions.append(pred)
        windows.append({"begin": begin, "end": end, "first_target": first,
                        "scored_tokens": end-first, "nll_sum": loss.double().sum().item()})
        # Store only a small logit sample; full-token NLL/prediction metrics below.
        if index < 4:
            sample = logits[:32].half().cpu()
            logit_samples.append(sample)
            if decoded is not None:
                ref = decoded["logit_samples"][index].float()
                total_squared_error += (sample.float()-ref).square().double().sum().item()
                total_reference_squared += ref.square().double().sum().item()
        del output, logits, inputs, targets, values
        if (index + 1) % 50 == 0:
            print(f"  scored {end-1:,}/{tokens.numel()-1:,} targets", flush=True)
    all_nll = torch.cat(nlls)
    all_pred = torch.cat(predictions)
    assert all_nll.numel() == tokens.numel()-1
    mean_nll = all_nll.double().mean().item()
    result = {"scored_tokens": all_nll.numel(), "mean_nll": mean_nll,
              "perplexity": math.exp(mean_nll),
              "next_token_accuracy": (all_pred == tokens[1:]).double().mean().item(),
              "windows": windows, "elapsed_seconds": time.perf_counter()-started}
    for label, reference in (("fp16", baseline), ("decoded", decoded)):
        if reference is not None:
            result[f"top1_agreement_with_{label}"] = (all_pred == reference["predictions"]).double().mean().item()
            result[f"mean_absolute_token_nll_difference_vs_{label}"] = (all_nll-reference["nll"]).abs().double().mean().item()
    if decoded is not None:
        result["sampled_logits_relative_l2_vs_decoded"] = math.sqrt(total_squared_error / total_reference_squared)
        result["sampled_logits_tokens"] = sum(x.shape[0] for x in logit_samples)
    return result, {"nll": all_nll, "predictions": all_pred, "logit_samples": logit_samples}


@torch.inference_mode()
def generation_trial(model, prompt, new_tokens):
    """Fixed-length greedy generation with KV cache; no EOS early exit.

    Prefill predicts the first new token. The remaining new_tokens-1 forward
    calls consume one token each. Synchronize phase boundaries for wall times.
    """
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = model(prompt, use_cache=True, logits_to_keep=1)
    next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    cache = output.past_key_values
    generated = [next_id]
    del output
    torch.cuda.synchronize()
    prefill_end = time.perf_counter()
    for _ in range(new_tokens-1):
        output = model(next_id, past_key_values=cache, use_cache=True, logits_to_keep=1)
        next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        cache = output.past_key_values
        generated.append(next_id)
        del output
    torch.cuda.synchronize()
    end = time.perf_counter()
    return {"prefill_ms": (prefill_end-started)*1000,
            "decode_ms_per_token": (end-prefill_end)*1000/(new_tokens-1),
            "total_ms": (end-started)*1000,
            "generated_ids": torch.cat(generated, dim=1).cpu().tolist()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "report/data/model_evaluation.json")
    parser.add_argument("--max-tokens", type=int, default=0, help="0 evaluates the full test split")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--timing-repeats", type=int, default=5)
    args = parser.parse_args()
    if os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_available():
        parser.error("Real CUDA execution required")
    if not 0 < args.stride < args.context or min(args.group_size, args.prompt_tokens, args.timing_repeats) < 1 or args.new_tokens < 2 or args.max_tokens < 0:
        parser.error("Invalid evaluation dimensions or repeats")
    import pyarrow.parquet as pq
    import transformers
    import triton
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.benchmark_linear import gpu_status
    torch.set_num_threads(1)
    torch.manual_seed(221)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    assets = json.loads((args.cache / "assets.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.cache / "model", local_files_only=True, trust_remote_code=False)
    text = "\n\n".join(pq.read_table(args.cache / "test.parquet", columns=["text"])["text"].to_pylist())
    # The corpus is intentionally longer than the model context; window below.
    tokens = tokenizer(text, add_special_tokens=False, return_tensors="pt",
                       verbose=False)["input_ids"][0]
    full_length = tokens.numel()
    if args.max_tokens:
        tokens = tokens[:args.max_tokens]
    if tokens.numel() <= args.prompt_tokens:
        parser.error("Not enough tokens for the generation prompt")
    sources = ["experiments/evaluate_model.py", "experiments/fetch_model_data.py",
               "quantization/linear_module.py", "quantization/custom_symmetric.py",
               "quantization/packing.py", "kernels/triton_linear.py"]
    payload = {"metadata": {"started_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "triton": triton.__version__,
                "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "gpu_before": gpu_status(), "assets": assets,
                "source_sha256": {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "token_ids_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                "full_test_tokens": full_length, "evaluated_tokens": tokens.numel(),
                "configuration": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}},
               "methodology": {"quality": "Concatenate raw test rows with two newlines; no BOS or added special tokens. Overlapping causal windows; score every token after the first exactly once. No KV cache for quality. FP16 is the baseline, including FP16-cast pretrained weights; checkpoint declares BF16.",
               "scope": "Quantize every nn.Linear beneath model.layers; embeddings, tied output head, norms, attention, and KV cache stay floating point. Custom symmetric [-7,7], FP32 scales, no calibration or outlier handling.",
               "timing": "Eager, batch one, fixed-length greedy generation from the first test tokens, with KV cache. Two warmup trials before repeats. Synchronized wall time includes Python dispatch and GPU work, excludes tokenization, loading, quantization, compilation, text decoding. No EOS early stopping; each mode may generate different tokens. Prefill includes first predicted token; decode covers remaining tokens. Fixed mode order; clocks unlocked; descriptive samples, not confidence intervals.",
               "memory": "Only one GPU model resident at a time. Tensor payload deduplicates tied storage. Report allocated/reserved CUDA allocator bytes after releasing evaluation outputs and clearing unused cache, plus generation peak after resetting peak statistics. Excludes driver/context and non-PyTorch allocations; conversion and quality peaks are not reported."},
               "modes": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline, decoded = None, None
    for mode in ("fp16", "decoded", "triton"):
        print(f"Loading {mode}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.cache / "model", local_files_only=True,
                    trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float16,
                    attn_implementation="sdpa").eval().cuda().requires_grad_(False)
        if args.context > model.config.max_position_embeddings:
            parser.error("Context exceeds model maximum")
        replacements = [] if mode == "fp16" else replace_transformer_linears(model, mode, args.group_size)
        gc.collect()
        torch.cuda.empty_cache()
        q, cache = quality(model, tokens, args.context, args.stride, baseline,
                           decoded if mode == "triton" else None)
        if mode == "fp16":
            baseline = cache
        elif mode == "decoded":
            decoded = cache
        del cache
        print(f"{mode}: perplexity={q['perplexity']:.4f}, top1 accuracy={q['next_token_accuracy']:.4%}", flush=True)
        prompt = tokens[:args.prompt_tokens].unsqueeze(0).cuda()
        for _ in range(2):
            generation_trial(model, prompt, args.new_tokens)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        memory = {"tensor_payload_bytes": tensor_payload(model),
                  "idle_allocated_bytes": torch.cuda.memory_allocated(),
                  "idle_reserved_bytes": torch.cuda.memory_reserved()}
        torch.cuda.reset_peak_memory_stats()
        trials = [generation_trial(model, prompt, args.new_tokens) for _ in range(args.timing_repeats)]
        memory.update(peak_generation_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_generation_reserved_bytes=torch.cuda.max_memory_reserved())
        timing = {k:summarize([t[k] for t in trials]) for k in ("prefill_ms", "decode_ms_per_token", "total_ms")}
        payload["modes"][mode] = {"quality": q, "memory": memory, "timing": timing,
                                  "replacements": replacements,
                                  "generated_ids": trials[0]["generated_ids"],
                                  "generation_deterministic_across_repeats": all(t['generated_ids']==trials[0]['generated_ids'] for t in trials)}
        args.output.write_text(json.dumps(payload, indent=2)+"\n")
        print(f"{mode}: generation median={timing['total_ms']['median']:.2f} ms; payload={memory['tensor_payload_bytes']:,} bytes", flush=True)
        del model, prompt
        gc.collect()
        torch.cuda.empty_cache()
    payload["metadata"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    payload["metadata"]["gpu_after"] = gpu_status()
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    print(f"Saved completed evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
