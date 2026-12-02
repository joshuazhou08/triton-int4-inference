"""Generate GPU performance figures, CSV, and LaTeX tables from benchmark.json."""

import csv
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/math221-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "report"
METHODS = {
    "fp16_original": ("Original FP16", "#2563a6", "o"),
    "fp16_predecoded": ("Predecoded FP16", "#278649", "s"),
    "python_reference": ("Python dequantize + linear", "#9a68a8", "^"),
    "triton_packed": ("Packed Triton (untuned)", "#d87822", "D"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimization", action="store_true", help="Plot optimization.json against the archived kernel")
    args = parser.parse_args()
    prefix = "optimization" if args.optimization else "benchmark"
    figure_prefix = "optimization_" if args.optimization else ""
    methods = METHODS if not args.optimization else {
        "fp16_original": METHODS["fp16_original"],
        "triton_baseline": ("Initial packed Triton", "#9a68a8", "^"),
        "triton_packed": ("Revised packed Triton", "#d87822", "D"),
    }
    data = json.loads((ROOT / f"data/{prefix}.json").read_text())
    if "finished_utc" not in data["metadata"]:
        raise RuntimeError("Benchmark has not completed; do not publish partial results")
    shapes = sorted({(c["out_features"], c["in_features"]) for c in data["cases"]})
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for mode, title in (("cuda_graph", "CUDA graph replay: repeated same tensors"),
                        ("cache_flushed_eager", "Cache-cleared eager execution (GPU event interval)")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for ax, (n, k) in zip(axes.flat, shapes):
            cases = sorted((c for c in data["cases"] if (c["out_features"], c["in_features"]) == (n,k)), key=lambda c:c["batch"])
            batches = [c["batch"] for c in cases]
            for method, (label, color, marker) in methods.items():
                stats = [c["timings"][mode][method] for c in cases]
                ax.plot(batches, [s["median_us"] for s in stats], marker=marker, color=color, label=label)
                ax.fill_between(batches, [s["p20_us"] for s in stats], [s["p80_us"] for s in stats], color=color, alpha=.12)
            ax.set(xscale="log", yscale="log", xticks=batches, xticklabels=batches,
                   xlabel="Batch size", ylabel="Latency (microseconds, log scale)", title=f"Weights: {n:,} × {k:,}")
            ax.grid(alpha=.2, which="major")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
        fig.suptitle(title)
        fig.savefig(ROOT / f"figures/{figure_prefix}latency_{mode}.pdf")
        fig.savefig(ROOT / f"figures/{figure_prefix}latency_{mode}.png", dpi=180)
        plt.close(fig)

    rows = []
    for c in sorted(data["cases"], key=lambda c:(c["out_features"],c["in_features"],c["batch"])):
        for mode in ("cuda_graph", "cache_flushed_eager"):
            t = c["timings"][mode]
            rows.append({"out_features": c["out_features"], "in_features": c["in_features"],
                         "batch": c["batch"], "mode": mode,
                         **{name+"_median_us": t[name]["median_us"] for name in methods},
                         "speedup_vs_fp16": t["fp16_original"]["median_us"] / t["triton_packed"]["median_us"],
                         "speedup_vs_python": t["python_reference"]["median_us"] / t["triton_packed"]["median_us"]})
            if args.optimization:
                rows[-1]["speedup_vs_initial"] = t["triton_baseline"]["median_us"] / t["triton_packed"]["median_us"]
    with (ROOT / f"data/{prefix}_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    table = []
    for c in sorted(data["cases"], key=lambda c:(c["out_features"],c["in_features"],c["batch"])):
        t = c["timings"]["cuda_graph"]
        table.append(f"{c['out_features']:,} $\\times$ {c['in_features']:,} & {c['batch']} & " +
                     " & ".join(f"{t[name]['median_us']:.2f}" for name in methods) +
                     f" & {t['fp16_original']['median_us']/t['triton_packed']['median_us']:.3f}" + r"\\")
    (ROOT / f"data/{prefix}_rows.tex").write_text("\n".join(table) + "\n" + r"\bottomrule" + "\n")
    macro = {}
    for mode, prefix in (("cuda_graph", "Graph"), ("cache_flushed_eager", "Eager")):
        ratios = [r["speedup_vs_fp16"] for r in rows if r["mode"] == mode]
        py = [r["speedup_vs_python"] for r in rows if r["mode"] == mode]
        macro[prefix+"MinSpeedup"] = f"{min(ratios):.3f}"
        macro[prefix+"MaxSpeedup"] = f"{max(ratios):.3f}"
        macro[prefix+"MinPythonSpeedup"] = f"{min(py):.3f}"
        macro[prefix+"MaxPythonSpeedup"] = f"{max(py):.3f}"
        macro[prefix+"Wins"] = str(sum(r>1 for r in ratios))
        if args.optimization:
            initial = [r["speedup_vs_initial"] for r in rows if r["mode"] == mode]
            macro[prefix+"MinInitialSpeedup"] = f"{min(initial):.3f}"
            macro[prefix+"MaxInitialSpeedup"] = f"{max(initial):.3f}"
    macro["BenchmarkCases"] = str(len(data["cases"]))
    prefix = "optimization" if args.optimization else "benchmark"
    if args.optimization:
        macro = {"Opt"+key: value for key,value in macro.items()}
    (ROOT / f"data/{prefix}_macros.tex").write_text("\n".join(
        f"\\newcommand{{\\{name}}}{{{value}}}" for name,value in macro.items()) + "\n")
    print(json.dumps(macro, indent=2))
    print(f"Saved plots, CSV, and LaTeX tables under {ROOT}")


if __name__ == "__main__":
    main()
