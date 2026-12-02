"""Render report figures and LaTeX tables from saved JSON; no torch required."""

import json
import os
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/math221-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "report"


def main():
    data = json.loads((ROOT / "data/results.json").read_text())
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    groups = [32, 64, 128, 256]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), constrained_layout=True)
    for ax, metric, title in zip(axes, ("custom_weight_error", "custom_output_error"),
                                ("Weight reconstruction", "Linear output (with bias)")):
        samples = [[100 * r[metric]["relative_l2"] for r in data["sweep"] if r["group_size"] == g] for g in groups]
        means = [statistics.mean(s) for s in samples]
        ax.plot(range(4), means, "o-", color="#2563a6", label="Mean over 5 seeds")
        ax.fill_between(range(4), [min(s) for s in samples], [max(s) for s in samples],
                        color="#2563a6", alpha=0.18, label="Observed min–max")
        ax.set(xticks=range(4), xticklabels=groups, xlabel="Weights per group", ylabel="Relative L2 error (%)", title=title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.savefig(figures / "group_size_error.pdf")
    fig.savefig(figures / "group_size_error.png", dpi=180)
    plt.close(fig)

    base = data["baseline"]
    code = [base["original_bytes"] / 1024, base["rows"] * base["columns"] / 1024]
    scales = [0, base["scale_bytes"] / 1024]
    labels = ["FP16", "INT8 codes"]
    for group in groups:
        row = next(r for r in data["sweep"] if r["group_size"] == group)
        code.append(row["packed_code_bytes"] / 1024)
        scales.append(row["scale_bytes"] / 1024)
        labels.append(f"INT4\nG={group}")
    fig, ax = plt.subplots(figsize=(8.5, 3.5), constrained_layout=True)
    ax.bar(labels, code, label="Weights / integer codes", color="#2563a6")
    ax.bar(labels, scales, bottom=code, label="FP32 scales", color="#e69735")
    for i, (c, s) in enumerate(zip(code, scales)):
        ax.text(i, c+s+3, f"{c+s:g}", ha="center", fontsize=9)
    ax.set(ylabel="Tensor payload (KiB)", ylim=(0, 295), title="Storage for 256 × 512 weights (1 KiB = 1024 bytes)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.15)
    fig.savefig(figures / "storage.pdf")
    fig.savefig(figures / "storage.png", dpi=180)
    plt.close(fig)

    rows = []
    for label, key in (
        ("Custom weights vs. original", "custom_weight_error"),
        ("TorchAO weights vs. original", "official_weight_error"),
        ("Custom output vs. FP16", "custom_output_error"),
        ("TorchAO output vs. FP16", "official_output_error"),
        ("Custom weights vs. TorchAO", "custom_vs_official_weight_error"),
        ("Custom output vs. TorchAO", "custom_vs_official_output_error"),
    ):
        m = base[key]
        rows.append(f"{label} & {m['mse']:.6g} & {m['max_abs']:.6g} & {100*m['relative_l2']:.4f}\\% " + r"\\")
    (ROOT / "data/error_rows.tex").write_text("\n".join(rows) + "\n" + r"\bottomrule" + "\n")
    rows = []
    for group in groups:
        samples = [r for r in data["sweep"] if r["group_size"] == group]
        w = statistics.mean(100*r["custom_weight_error"]["relative_l2"] for r in samples)
        y = statistics.mean(100*r["custom_output_error"]["relative_l2"] for r in samples)
        rows.append(f"{group} & {w:.3f}\\% & {y:.3f}\\% & {samples[0]['packed_bytes']:,} " + r"\\")
    (ROOT / "data/sweep_rows.tex").write_text("\n".join(rows) + "\n" + r"\bottomrule" + "\n")
    tests = data["tests"]
    commands = {
        "CodeMismatches": str(base["code_mismatches"]),
        "TestsPassed": str(tests["passed"]), "TestsSkipped": str(tests["skipped"]),
        "TestCount": str(tests["run"]),
        "NoBiasError": f"{100*base['custom_output_without_bias_error']['relative_l2']:.4f}",
        "OddPackedBytes": f"{data['odd_width']['packed_bytes']:,}",
        "PythonVersion": data["metadata"]["python"],
        "TorchVersion": data["metadata"]["torch"],
        "TorchAOVersion": data["metadata"]["torchao"],
    }
    (ROOT / "data/macros.tex").write_text("\n".join(
        f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in commands.items()
    ) + "\n")
    print(f"Figures and LaTeX tables written to {ROOT}")


if __name__ == "__main__":
    main()
