# Motivation

All five matched cases are complete on the Apple M5 Pro and the NVIDIA RTX 4060 Laptop GPU. See the [paired results](report/matched_gpu_comparison.md), [progress report](report/progress_report.pdf), and [reproduction guide](MATCHED_GPU.md).

## Batching

For a simple neural network lyaer: $z = Wx + b$, suppose weight matrix $W \in \mathbb{R}^{n \times n}$. For usual 16 bit floating point, loading in W requires $2n^2$ bytes. Usually, this weight matrix is too large to fit into the fast on chip cache. It usually resides in GPU VRAM (slower, larger), and is read back and forth to the chip (CPU) cache. Additionally, matrix multiplication for $Wx$ requires $2n^2$ FLOPs (floating point operations), as for each row of W, we compute:
$$y_i = \sum_{j = 1}^{n} W_{ij}x_j$$

It is clear that there are (n - 1) additions and n multplications for each row. Since there are n rows, we end up with

$$ n(n + n - 1) \approx 2n^2 $$

Assume we have B inputs: $\{x_1, x_2, ...,\ x_B\}$. Without batching, we read the weight matrix back and forth six times, and the **arithmetic intensity** is then:

$$I = \frac{\text{FLOPS}}{\text{bytes transferred}} \approx \frac{2n^2}{2n^2} = \boxed{ 1 \ \text{FLOP/byte}}$$

This is quite low for a modern GPU. Batching helps as we can do matrix-matrix multiplication:

$$Y = WX, \ X \in \mathbb{R} ^ {n \times B}$$

In doing so, every time we transfer the bytes needed for W, we perform the operations needed for B of the inputs. Hence (ignoring activations) we get:

$$I \approx \boxed{B \ \text{FLOPs/byte}}$$

### Small Batch Sizes

For token inference at small batch sizes, loading model weights repeatedly from VRAM to on chip cache can limit performance as seen by the measure of arithmetic intensity given batch size B. We can reduce the precision we operate at, but this can hurt accuracy.

## Our Proposal

We can store the model's weights as 4-bit integers while keeping the activations as floating-point numbers during inference. This should quadruple (16 divided by 4) our arithmetic intensity, ignoring bias.

Consider layer:
$$ Y = XW + b $$

- X: **Activations**: The input values to the layer, represented using FP16.
- W: **Weights**: The learned parameters of the neurla network, stored as 4 bit integers instead of FP16.
- b: **Bias**: Bias. Stored as FP16. We will only quantize the weights as bias is much smaller.

### Quantizing the weights.

Suppose original weights:

$$
\begin{bmatrix}
0.27 & -0.83\\
1.42 & 0.51
\end{bmatrix}
$$

We can approximate each weight as $ w_i \approx sq_i $ where $q_i$ is a signed 4 bit integer in [-8, 7].

$$
q_i = \text{clip}(\text{round}(\frac{w_i}{s}, -8, 7))
$$

For example, using $s = 0.2$:

$$
0.27 \approx 0.2(1) = 0.2
$$

$$
-0.83 \approx 0.2(-4) = -0.8
$$

Notice that in quantizing, we do lose some accuracy. Larger s results in more loss of accuracy. Hence, we can try to group weights together and maybe even have an "offset" to 0 mean groups of weights to allow for smaller s:

$$
\boxed{\hat{w_i} = s_gq_i + b_g} \ \ \text{(g indexes the weight group)}
$$

**A big part of this project than also becomes finding an algorithm to get a good bias to allow for smallest s while reducing clipping.**

- We can also try techniques like mixed precision, where we find the numbers that are massive outliers and save them in a separate full precision sparse matrix, and quantize the other elements.

# Implementation

1. Compare our custom symmetric groupwise quantizer against official TorchAO quantization functions (see below).

2. A custom Triton GPU kernel is implemented and optimized (see below).
   - Load packed 4-bit weights
   - Unpack and rescale them and add bias within the kernel
   - Multiply with floating-point activations
   - Output floating-point activations
   - The kernel never reconstructs the entire weight matrix in GPU memory.
   - GPU correctness and memory-access checks pass. The original kernel and
     its measurements are preserved alongside the optimized implementation.
3. Real-model integration and evaluation are implemented for SmolLM2-135M.
   - All 210 Transformer linear projections can use our packed kernel.
   - Full WikiText-2 evaluation shows a substantial quality loss and slower
     eager generation, despite lower storage. See the real-model results below.

# Project structure

```text
quantization/
    custom_symmetric.py          Our hand-written quantization math
    packing.py                   Lossless packing of two signed INT4 codes per byte
    linear_module.py             Packed nn.Linear adapter and model replacement
    torchao_reference.py         Adapter calling official TorchAO quantizers
kernels/
    triton_linear.py             Optimized packed-INT4 / FP16 linear kernels
    triton_baseline.py           Archived initial kernel for comparisons
examples/
    demo_custom_quantization.py  Custom quantization error, packing checks, and storage
    compare_quantizers.py        Compares custom, TorchAO, and floating-point results
    demo_triton_linear.py        Checks kernel arithmetic against the same weights
tests/
    test_custom_symmetric.py
    test_packing.py
    test_torchao_reference.py
    test_triton_linear.py
    test_model_integration.py
experiments/
    collect_report_data.py      Reproduce report measurements and test log
    plot_report.py              Generate figures and LaTeX tables from saved data
    compile_triton_kernel.py    Offline NVIDIA compilation check (no GPU execution)
    benchmark_linear.py        GPU timing sweep with raw samples and correctness checks
    plot_benchmarks.py          GPU latency plots, CSV, and LaTeX tables
    tune_triton.py              Tile/vector candidate sweep
    tune_split_k.py             Parallel reduction candidate sweep
    profile_linear.py           Minimal launch target for GPU profiling
    fetch_model_data.py         Download pinned model/tokenizer/test assets
    evaluate_model.py           Model quality, generation latency, and memory
    plot_model_evaluation.py    Model-result figures and tables
report/
    progress_report.tex         LaTeX progress write-up
    progress_report.pdf         Compiled report
    performance_report.tex      GPU benchmark methods and results
    performance_report.pdf      Compiled performance report
    data/                       Raw measurements, test log, and generated tables
    figures/                    PDF and PNG plots
requirements.txt                Pinned PyTorch/TorchAO dependencies
requirements-report.txt         Additional plotting dependency
requirements-kernel.txt         Pinned Triton dependency for GPU kernel work
requirements-model.txt          Pinned model-evaluation dependencies
```

The former `quantization.py` and `demo_quantization.py` were our own code,
not official PyTorch examples. They have been moved and renamed as shown above.
Import an implementation explicitly; both expose `quantize_groupwise`,
`dequantize_groupwise`, and `linear`.

## Custom quantizer and official reference

Both use weights shaped `[out_features, in_features]`, with contiguous groups
along each row (default size 128), and compute `Y = X @ weight.T + bias`.

- **Custom:** implements `scale = max(abs(weights)) / 7`, rounding, clipping to
  `[-7, 7]`, and reconstruction ourselves using torch tensor operations.
- **TorchAO reference:** calls the official `choose_qparams_affine`,
  `quantize_affine`, and `dequantize_affine` functions with
  `MappingType.SYMMETRIC`, block size `(1, group_size)`, and explicit bounds
  `[-7, 7]`. It never calls our custom quantizer. See the
  [TorchAO primitives source for the pinned release](https://github.com/pytorch/ao/blob/v0.13.0/torchao/quantization/quant_primitives.py).

The bounds deliberately match our custom algorithm, leaving INT4 code `-8`
unused. This is an **official-library numerical reference configured for our
experiment**, not TorchAO's default `Int4WeightOnlyConfig` or its packed inference
kernel. Both paths use FP32 scales and quantization arithmetic, support partial
final groups, and accept FP16, BF16, or FP32 weights and activations.
The TorchAO adapter requires group size >= 2; the custom implementation also
supports size 1. The adapter retains padded codes internally and crops decoded
weights to their original shape.

Small differences are expected: TorchAO retains its default FP32 epsilon floor
for scales (`~1.19e-7`), whereas our custom code uses the smallest normal FP32
value for nonzero groups and scale 1 for zero groups. Both reconstruct zero
groups as zero, but very small nonzero weights can differ. Floating-point
rounding near quantization thresholds can also produce different integer codes.
The comparison reports these differences rather than assuming exact equality.

## Storage and computation

Quantization first returns one code per byte in an unpacked `torch.int8` tensor.
**Actual 4-bit storage is now available** through `packing.pack_groupwise`:
it stores two codes per `torch.uint8` byte and retains the FP32 group scales.
Packing is lossless: unpacking recovers the exact integer codes and adds no
quantization error. The TorchAO comparison still uses its unpacked reference.

The packed layout is row-major, with each row packed independently:

- Column `2*j` occupies bits 0–3 of byte `j`; column `2*j+1` occupies bits 4–7.
- Signed codes use four-bit two's complement: `-8` is `0x8`, `-1` is `0xF`.
  For example, `[-8, 7]` packs into byte `0x78`. The storage format supports
  `[-8, 7]`, although our symmetric quantizer only produces `[-7, 7]`.
- An odd row width leaves the final high four bits zero. The original width
  is retained in `PackedGroupwiseInt4.in_features` to remove this padding.
- Scales remain indexed by original column: `scales[row, column // group_size]`.
  Packing does not add padding at group boundaries.

For `R` rows, `C` columns, and group size `G`, the tensor payload is
`R * ceil(C / 2) + 4 * R * ceil(C / G)` bytes, including padding and FP32 scales.
For the default `256 x 512` layer with group size 128, that is **69,632 bytes**
versus **262,144 bytes** for FP16 weights: about **3.765x smaller**. These counts
exclude bias, Python metadata, allocator overhead, and temporary tensors.
The demo retains multiple representations for checking; its storage report
describes each representation separately, not peak memory usage.

```python
import torch
from quantization import custom_symmetric
from quantization.packing import pack_groupwise, unpack_groupwise

layer = torch.nn.Linear(512, 256, dtype=torch.float16)
x = torch.randn(4, 512, dtype=torch.float16)
quantized = custom_symmetric.quantize_groupwise(layer.weight, group_size=128)
packed = pack_groupwise(quantized)  # Owns packed bytes and a copy of the scales.
print(packed.storage_nbytes)
# For Python correctness checks only:
restored = unpack_groupwise(packed)
y = custom_symmetric.linear(x, restored, layer.bias)
```

`unpack_groupwise` allocates a full int8 matrix, and `linear` then reconstructs
full floating-point weights. Activations and bias remain floating point.
The separate **Triton kernel now reads packed bytes and rescales tiles inside
the kernel**, without materializing those full matrices. The custom Python
demo remains the numerical/storage baseline; it does not measure speedup.

## Triton linear kernel

`kernels.triton_linear.linear(x, packed, bias)` consumes `PackedGroupwiseInt4`
directly. Packed loads follow contiguous input columns, decode both four-bit
codes per byte, and reuse scales for aligned groups. Decoded weights are rounded
to FP16 before multiplication, matching the Python reference. Accumulation and
bias addition use FP32; outputs are FP16.

The current dispatch uses:

- A vector reduction for one input with at most 512 features.
- Matrix tiles with 16 or 32 batch rows, 32 output columns, and 64 or 128
  input columns per reduction step.
- Two parallel reduction parts for at least 2048 input features and batches
  up to 16. A second kernel combines the FP32 partial outputs and adds bias.
  This path allocates `8 * batch * out_features` temporary bytes.

No path reconstructs a full int8 or floating-point weight matrix. These are
fixed choices from RTX 4060 tuning sweeps, not runtime autotuning. Activations
stay FP16; this is weight-only quantization, not integer activation arithmetic.

Current support: FP16 activations, optional floating-point bias (cast to FP16),
arbitrary positive group sizes, odd feature counts, and arbitrary leading batch
dimensions. Noncontiguous activations are copied to a contiguous buffer;
packed bytes and FP32 scales must already be contiguous on the same device.
Empty batches return empty outputs. The function is inference-only.

```bash
python -m pip install -r requirements-kernel.txt

# Run on a working CUDA GPU:
python -m examples.demo_triton_linear
python -m unittest discover -s tests -p test_triton_linear.py -v

# Explicit CPU simulation if CUDA is unavailable (set before Python starts):
TRITON_INTERPRET=1 python -m examples.demo_triton_linear
TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_triton_linear.py -v

# Compile NVIDIA SM80 variants to PTX/cubin without executing them:
python -m experiments.compile_triton_kernel --arch 80
```

```python
import torch
from kernels.triton_linear import linear
from quantization.custom_symmetric import quantize_groupwise
from quantization.packing import pack_groupwise

layer = torch.nn.Linear(512, 256, device="cuda", dtype=torch.float16)
x = torch.randn(4, 512, device="cuda", dtype=torch.float16)
packed = pack_groupwise(quantize_groupwise(layer.weight, group_size=128))
y = linear(x, packed, layer.bias)
```

The kernel demo first compares against **the same quantized weights** evaluated
by the Python reference, isolating kernel arithmetic error from quantization
error. It separately compares against the original FP16 layer. Agreement with
the reference is checked with `atol=2e-3, rtol=2e-3`; floating-point reduction
order can differ, so kernel output is not promised to be bitwise identical.

Local validation of the optimized paths: **26 tests pass with no skips** on
the RTX 4060 Laptop GPU (8 GB), driver 550.144.03, PyTorch 2.8.0+cu128, and
Triton 3.4.0. All five kernel tests also pass in the CPU interpreter. Tests
cover vector/matrix/split reductions, odd tails, partial groups, signed codes,
and optional bias. Logs are in `report/data/optimized_gpu_tests.txt` and
`report/data/optimized_interpreter_tests.txt`.

Compute Sanitizer reported one `cuCtxGetLimit` API error during cuBLAS
initialization, with no invalid memory accesses reported. A separate memcheck
run over the five kernel tests, with `--report-api-errors no`, passed with
**zero reported errors**. Both logs are retained in
`report/data/optimized_memcheck.txt` and `optimized_memory_only.txt`; API-error
suppression is explicit, so this is not an entirely clean API diagnostic.

The earlier GPU-detection failure was caused by the sandbox hiding NVIDIA
device files; the laptop's driver works. GPU checks run outside that sandbox.
Nsight Compute hardware-counter profiling remains unavailable because the
driver denies counter access (`ERR_NVGPUCTRPERM`). Tuning uses measured timing
and compiler register/spill counts; it does not establish hardware bottlenecks.
See Triton's [matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
and [interpreter/debugging guide](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html).

## Optimized GPU results

A new sweep measures both kernel versions and FP16 in the same run. Across
16 layer/batch cases, CUDA graph medians show **6.74–19.68x speedup over the
initial kernel**. Relative to FP16, ratios range from **0.714x to 4.207x**, with
lower median latency in **11/16 cases**. Cache-cleared eager ratios versus FP16
range from **0.833x to 2.445x**, also lower in 11/16 cases. Near-ties are not
statistically established wins; laptop clocks and desktop activity are uncontrolled.

For `[11008, 4096]` weights at batch 1, graph medians are **767.13 µs FP16**,
**2002.15 µs initial Triton**, and **182.37 µs optimized Triton**. Other shapes
still favor FP16; storage compression alone does not guarantee faster execution.
All 16 cases pass the same-weight numerical check before timing.

See the updated [progress PDF](report/progress_report.pdf),
[optimization write-up](report/optimization.tex),
[raw measurements](report/data/optimization.json), and
[summary CSV](report/data/optimization_summary.csv). Candidate sweeps are saved
in `report/data/tuning.json` and `tuning_split_k.json`. The largest shape was
not used to choose configurations. The real-model experiment below tests
whether these layer-level gains transfer to actual inference.

## Real-model results: an important limitation

Evaluated **SmolLM2-135M** on the **entire WikiText-2 raw test split**: 304,977
next-token targets, context 1024, stride 512, each target counted once.
All **210 attention/MLP linear projections** use group size 128; embeddings,
the tied output head, normalization, attention, and KV cache remain floating
point. The downloaded checkpoint declares BF16; all comparisons here use an
FP16-cast baseline.

| Measurement | Original FP16 | Our packed INT4 |
|---|---:|---:|
| Perplexity (lower is better) | 14.81 | 23.04 |
| Next-token accuracy | 47.09% | 40.89% |
| Model tensor payload | 256.57 MiB | 108.12 MiB |
| Generation wall time, median | 1.107 s | 1.888 s |
| Peak allocated GPU memory during generation | 269.40 MiB | 120.98 MiB |

**Perplexity increases 55.5%, next-token accuracy drops 6.19 percentage points,
and generation is 1.70x slower.** These are different quality metrics: a
55.5% increase in perplexity does not mean a 55.5% drop in task accuracy.
Tensor payload is **2.37x smaller**, including components left unquantized.

A control that reconstructs the same INT4 weights once and uses PyTorch linear
also gets **23.04 perplexity**. It agrees with Triton's top prediction on
**99.682%** of targets. The main quality loss therefore comes from our current
quantization scheme; the kernel adds comparatively small whole-model numerical
differences. No outlier handling or calibration is implemented.

Generation uses batch one, a 128-token prompt, and exactly 64 greedy output
tokens with KV cache. Five warmed eager measurements include Python dispatch
and GPU work; they exclude loading, tokenization, conversion, compilation,
and decoding IDs to text. Modes run in a fixed order with unlocked laptop
clocks. Peak memory is measured by the PyTorch CUDA allocator during generation,
not during conversion or quality evaluation; it excludes driver/context memory.
These results cover one small model and one corpus, not general task quality.

Use `PackedLinear` from `quantization.linear_module` to wrap an FP16 linear
layer, or `replace_transformer_linears(model, "triton", group_size=128)` for
Llama-style models with projections under `model.layers`. The adapter owns
packed buffers and releases the original weights. It supports inference with
FP16 activations; move it with `.to(device)`, not `.half()` (scales need FP32).
The `"decoded"` replacement mode is the PyTorch numerical control.

```bash
python -m pip install -r requirements-model.txt
python -m experiments.fetch_model_data
python -m experiments.evaluate_model
# Requires requirements-report.txt:
python -m experiments.plot_model_evaluation
# Short integration smoke run with separate output:
python -m experiments.evaluate_model --max-tokens 2048 --new-tokens 8 --timing-repeats 2 --output /tmp/model-smoke.json
```

Downloads use pinned revisions and safetensors without remote Python code,
and live in the ignored `.cache/model-eval/` directory. Sources:
[model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M),
[dataset card](https://huggingface.co/datasets/Salesforce/wikitext), and
[perplexity protocol](https://huggingface.co/docs/transformers/perplexity).
See [raw results](report/data/model_evaluation.json),
[summary CSV](report/data/model_summary.csv), and the
[updated report](report/progress_report.pdf). The next priority is reducing
quality loss using a separate calibration/validation split, starting with
smaller groups or selectively retaining sensitive layers in FP16.

## Initial GPU performance baseline

Benchmarked the RTX 4060 Laptop GPU across weight shapes `[256, 512]`,
`[1024, 1024]`, `[4096, 4096]`, and `[11008, 4096]`, with batch sizes 1, 4,
16, and 64. All use FP16 activations/bias and group size 128. Every case passes
the kernel-vs-same-weights numerical check before timing. The kernel was not
changed or tuned during the study.

**The initial Triton kernel was slower than FP16 in all 16 cases.** Its speedup
ratio (`FP16 time / Triton time`) is 0.059–0.301x under repeated CUDA graph
execution, and 0.070–0.394x under cache-cleared eager timing. Equivalently, it
is about 3.3–17.0x slower and 2.5–14.3x slower, respectively. Packed storage
still reduces weight/scale payload by 3.765x; that has not translated into a
latency improvement for this initial kernel.

The study compares original FP16, predecoded FP16 (same quantized weights,
decoded once), our Python reference (dequantizes every call), and packed Triton.
CUDA graph timings remove Python dispatch during replay and reuse the same
tensors without flushing the cache. Eager samples clear L2 first, outside the
GPU event interval, and can include dispatch gaps. They are not end-to-end
application wall timings. Setup, compilation, and quantization are excluded.
Results use three randomized timing rounds, medians, and descriptive 20th–80th
percentile bands. Desktop GPU activity and unlocked clocks limit repeatability.

See the [performance PDF](report/performance_report.pdf),
[LaTeX source](report/performance_report.tex), [raw JSON](report/data/benchmark.json),
and [summary CSV](report/data/benchmark_summary.csv). These archived results
remain unchanged. The new comparison remeasures both kernel versions together.

```bash
python -m pip install -r requirements-kernel.txt
python -m experiments.benchmark_linear --include-baseline --output report/data/optimization.json
# Plotting also requires requirements-report.txt:
python -m experiments.plot_benchmarks --optimization
# Regenerate plots from the preserved initial measurements:
python -m experiments.plot_benchmarks
```

Run with access to CUDA device files, outside the restrictive sandbox used for
ordinary file edits. The benchmark refuses interpreter mode. A short smoke
run can use `--quick --rounds 1 --output /tmp/benchmark-smoke.json`; the default
output is `report/data/benchmark_latest.json` so it does not overwrite the
archived baseline. Use the explicit output above for the optimization plots.

## Setup and usage

Use Python 3.10–3.13. Dependencies pin PyTorch 2.8.0 and TorchAO 0.13.0, a
[compatible release pair](https://github.com/pytorch/ao/issues/2919).
Run commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Official TorchAO vs our custom implementation, using identical inputs:
python -m examples.compare_quantizers

# Custom quantization, exact packing round trip, and payload size:
python -m examples.demo_custom_quantization
# Exercise odd row widths and partial groups:
python -m examples.demo_custom_quantization --in-features 513 --group-size 127

# Requires a CUDA-enabled PyTorch installation and an accessible GPU:
python -m examples.compare_quantizers --device cuda --group-size 64
```

```python
import torch
from quantization import torchao_reference

layer = torch.nn.Linear(512, 256, dtype=torch.float16)
x = torch.randn(4, 512, dtype=torch.float16)
quantized = torchao_reference.quantize_groupwise(layer.weight, group_size=128)
weight_hat = torchao_reference.dequantize_groupwise(quantized)
y = torchao_reference.linear(x, quantized, layer.bias)
```

Keep weights, activations, and bias on the same device. To use our implementation,
import `custom_symmetric` instead. The comparison prints dependency versions,
weight/output errors against the original floating-point layer, errors between
the two quantizers, and integer code mismatches, using a fixed random seed.

# Evaluation

The [LaTeX progress report](report/progress_report.tex) and its
[compiled PDF](report/progress_report.pdf) document the work completed so far,
CPU measurements, group-size/error plots, and storage comparisons.
They also include the implemented Triton kernel, GPU correctness validation,
and performance tables/plots. The separate performance report gives a focused
account of the GPU timing methodology and results.
[Raw run data](report/data/results.json) and the [test log](report/data/tests.txt)
are saved alongside it. To regenerate measurements and figures, install
`requirements-report.txt`, then run `python -m experiments.collect_report_data`
and `python -m experiments.plot_report` from the project root. The report
includes PDF build commands. GPU data and plots are regenerated separately
with the benchmark and plotting commands above. These studies use synthetic FP16
layers; the separate real-model experiment above measures language-model
quality, eager generation latency, and generation memory.

Tests cover hand-calculated results, rounding, partial groups, noncontiguous
weights, zero/tiny groups, reconstruction error, and floating-point linear
outputs. They also compare our algorithm against actual TorchAO calls. CUDA
tests run when available. Packing tests cover every byte pattern, signed codes,
odd widths, partial groups, noncontiguous tensors, exact reconstruction/output
preservation, and payload sizes. Kernel tests additionally cover masked tile
tails, every signed INT4 code, group boundaries, optional bias, input layouts,
and validation of malformed inputs. Kernel execution tests skip without CUDA
unless CPU interpretation is explicitly enabled. The progress report includes
the optimization and real-model results. Improving model quality, comparing
against optimized library INT4 inference, and evaluating additional models
and workloads remain future work.
