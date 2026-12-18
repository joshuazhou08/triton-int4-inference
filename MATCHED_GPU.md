# Matched Apple and NVIDIA inference experiment

All five cases are complete on both GPUs. The [Apple trials](report/data/matched_gpu_macbook.json), [NVIDIA trials](report/data/matched_gpu_nvidia.json), [paired comparison](report/matched_gpu_comparison.md), and [progress report](report/progress_report.pdf) are archived here. The commands below reproduce the experiment. Choose a different output path for a new run to preserve the recorded trials.

Both runners load the same pinned model revisions and use the exact same packed weights, scales, and calibration adjustments from `bundle/`. Tensor names, revisions, token IDs, and SHA-256 hashes are in `bundle/manifest.json`. The first run downloads the two public BF16 checkpoints from Hugging Face.

| Checkpoint | Recipes |
|---|---|
| SmolLM2-135M | BF16, symmetric INT4 with groups of 128 |
| Qwen2.5-1.5B | BF16, symmetric INT4 with groups of 128, calibrated INT4 with groups of 32 |

Both INT4 recipes cover the transformer block linear projections. Embeddings, the output head, activations, and KV state use BF16. Symmetric INT4 uses per-group FP32 scales. Calibrated INT4 uses per-group signed FP16 scales and includes the fitted parameter adjustments. The weights were exported once. The CUDA loader changes the nibble encoding losslessly and keeps the quantized values and scales intact.

## Get the exact benchmark inputs

Run from the root of the GitHub checkout. The release stores the input ZIP in 20 parts. The commands cache the downloads, reassemble the ZIP, and check its SHA-256 before extraction. Use the same `bundle/` for retries. The runner verifies each weight file and the comparison checks each case against the MacBook run.

```bash
bash <<'BASH'
set -e
parts=.cache/matched-gpu-inputs
release=https://github.com/joshuazhou08/triton-int4-inference/releases/download/matched-gpu-inputs-v1
mkdir -p "$parts"
for index in {0..19}; do
  number=$(printf '%02d' "$index")
  name="matched-gpu-inputs.zip.part-$number"
  if [ ! -f "$parts/$name" ]; then
    curl --fail --location --retry 3 --output "$parts/$name.tmp" "$release/$name"
    mv "$parts/$name.tmp" "$parts/$name"
  fi
done
cat "$parts"/matched-gpu-inputs.zip.part-?? > matched-gpu-inputs.zip
python3 - <<'PY'
from experiments.matched_protocol import sha256

expected = "283a74deb606522ca76d484f69641b011798813f52cbea06bf45b8cdce8087b3"
if sha256("matched-gpu-inputs.zip") != expected:
    raise SystemExit("Archive checksum mismatch. Re-download the cached parts.")
PY
unzip -q matched-gpu-inputs.zip
BASH
```

If you have the shared `matched-gpu-experiment.zip`, it already contains the same `bundle/`. Extract its `bundle/*` into the checkout to use the GitHub source and archived report data.

## Run on NVIDIA

Use the project’s working CUDA environment on Linux or WSL2 with Python 3.10–3.12. For a fresh environment with a driver compatible with the CUDA 12.8 build, use these commands. See [PyTorch’s installation options](https://pytorch.org/get-started/previous-versions/) for other driver and wheel combinations.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.4.0 transformers==4.53.3 huggingface-hub==0.34.3 safetensors==0.8.0
```

Run the correctness checks and benchmark from the checkout. Confirm that `nvidia-smi` sees the NVIDIA GPU and that the CUDA test suite actually executes. The larger checkpoint has about 2.9 GiB of BF16 weights. The benchmark loads one model variant at a time.

```bash
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False); print(torch.cuda.get_device_name())'
python -m unittest discover -s tests -p test_triton_linear.py
python -m experiments.benchmark_matched_gpu --backend cuda --bundle bundle \
  --output report/data/matched_gpu_nvidia.json
```

Generate the two-GPU comparison after all five cases finish. The command checks that the two runs used the same protocol, revisions, test tokens, and weight artifacts.

```bash
python -m experiments.compare_matched_gpu report/data/matched_gpu_macbook.json \
  report/data/matched_gpu_nvidia.json --output report/matched_gpu_comparison.md
```

For a run from the full experiment ZIP outside a checkout, use `--output nvidia.json` for the benchmark and compare `macbook.json` with `nvidia.json`.

## Finish the progress report

1. Archive `report/data/matched_gpu_nvidia.json` and `report/matched_gpu_comparison.md`. The NVIDIA JSON should have five model/recipe rows, with three trials at each prompt length and 4,096 scored targets in each row.
2. Update `report/matched_gpus.tex` and the pending-run statements in `report/progress_report.tex`. Report each GPU’s speedup versus its own BF16 baseline and whether calibrated Qwen stays within 5% of BF16 perplexity. Include long-prompt first-token latency and note any tradeoffs across the two stacks.
3. Rebuild `report/progress_report.pdf` with `tectonic progress_report.tex` from `report/`. Verify the numbers against the raw JSON and keep the report at 15 pages or fewer.

## Reproduce on the MacBook

Install MLX and MLX LM with `python -m pip install mlx==0.32.5 mlx-lm==0.32.2` in an Apple Silicon Python environment. Run from the extracted directory.

```bash
python -m experiments.benchmark_matched_gpu --backend mlx --bundle bundle --output macbook.json
```

## What the results measure

- **Timing.** Batch one, the same 512- and 4,096-token WikiText-2 prompt prefixes, 1,024-token prefill chunks, and 64 greedy output tokens. First-token latency starts with the prompt IDs already on the device. Decode throughput uses the following 63 tokens. The JSON contains the median and all three synchronized trials after one warmup at each length.
- **Quality.** Teacher-forced perplexity on the same 4,096 held-out WikiText-2 targets with a growing BF16 KV cache. Evaluate the Qwen calibrated recipe against the 5% relative perplexity target on each GPU.
- **Weights.** Payload counts model parameters and quantized weight buffers. It excludes KV state, temporary tensors, allocator overhead, and host copies.

The comparison measures the Apple/MLX and NVIDIA/PyTorch stacks. Attention implementations, prefill kernels, cache allocation, dispatch, and floating-point arithmetic can differ. The per-device ratios use each stack’s own BF16 baseline. The runner records the GPU model and package versions with the result.
