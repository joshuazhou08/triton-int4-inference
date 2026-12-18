"""Plot the archived Qwen prefill timing sweep for the progress report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


report = Path(__file__).resolve().parent
archive = json.loads((report / "data/apple_mlx_runs.json").read_text())
rows = archive["runs"]["qwen2.5-1.5b-int4-prefill.json"]["tuning"]
paths = [
    ("float32", "Calibrated INT4, FP32", "#9c562d", "o", "-"),
    ("float16", "Calibrated INT4, FP16", "#78608f", "D", "-"),
    ("native", "Calibrated INT4, BF16", "#126356", "s", "-"),
    ("mlx-int4-g64", "MLX INT4, equal payload", "#34476c", "^", "--"),
]

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "pdf.fonttype": 42})
figure, axis = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
for path, label, color, marker, style in paths:
    series = sorted(
        (row for row in rows if row["path"] == path), key=lambda row: row["step_size"]
    )
    axis.plot(
        [row["step_size"] for row in series],
        [row["ttft_ms"] / 1000 for row in series],
        label=label, color=color, marker=marker, linestyle=style,
        linewidth=1.85, markersize=5,
    )
axis.set_xticks([1024, 2048, 4096], labels=["1,024", "2,048", "4,096"])
axis.set_xlabel("Prefill chunk (tokens)")
axis.set_ylabel("Time to first token (s)")
axis.set_ylim(1.15, 1.86)
axis.grid(axis="y", alpha=0.22)
axis.spines[["top", "right"]].set_visible(False)
axis.legend(loc="upper right", frameon=False, fontsize=8.8)
figure.savefig(report / "figures/apple_prefill_tuning.pdf", bbox_inches="tight")
