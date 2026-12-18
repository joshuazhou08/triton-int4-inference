"""Compare only runs that used the same model, artifact hashes, and protocol."""

import argparse
import json
from pathlib import Path


def compare(left, right):
    if left["protocol"] != right["protocol"]:
        raise ValueError("measurement protocols differ")
    tables = []
    for report in (left, right):
        entries = {(row["model"], row["recipe"]): row for row in report["results"]}
        if len(entries) != len(report["results"]):
            raise ValueError("a report contains duplicate model/recipe results")
        tables.append(entries)
    if not tables[0] or set(tables[0]) != set(tables[1]):
        raise ValueError("both reports must contain the same model/recipe cases")

    headings = [report["device"]["gpu"] for report in (left, right)]
    lines = [
        f"GPU A: {headings[0]} ({left['backend']}). GPU B: {headings[1]} ({right['backend']}).",
        "",
        "| Model | Recipe | Prompt | GPU A TTFT (ms) | GPU B TTFT (ms) | GPU A tok/s | GPU B tok/s | GPU A speedup vs BF16 | GPU B speedup vs BF16 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    quality = [
        "",
        "| Model | Recipe | GPU A perplexity | GPU B perplexity | GPU A PPL Δ vs BF16 | GPU B PPL Δ vs BF16 | GPU A weight GiB | GPU B weight GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (model, recipe), a in tables[0].items():
        b = tables[1][model, recipe]
        if any(a[key] != b[key] for key in ("case_id", "revision", "artifact_sha256")):
            raise ValueError(f"checkpoint, packed artifact, or tokens differ for {model}/{recipe}")
        ppl_a, ppl_b = a["quality"]["perplexity"], b["quality"]["perplexity"]
        baseline_a, baseline_b = (table[model, "bf16"] for table in tables)
        delta_a = ppl_a / baseline_a["quality"]["perplexity"] - 1
        delta_b = ppl_b / baseline_b["quality"]["perplexity"] - 1
        quality.append(
            f"| {model} | {recipe} | {ppl_a:.3f} | {ppl_b:.3f} | {delta_a:+.2%} | "
            f"{delta_b:+.2%} | {a['weight_payload_bytes']/1024**3:.3f} | "
            f"{b['weight_payload_bytes']/1024**3:.3f} |"
        )
        for length in left["protocol"]["prompt_lengths"]:
            key = str(length)
            t_a, t_b = a["timing"][key], b["timing"][key]
            gain_a = t_a["decode_tok_s"] / baseline_a["timing"][key]["decode_tok_s"]
            gain_b = t_b["decode_tok_s"] / baseline_b["timing"][key]["decode_tok_s"]
            lines.append(
                f"| {model} | {recipe} | {length} | {t_a['ttft_ms']:.1f} | {t_b['ttft_ms']:.1f} | "
                f"{t_a['decode_tok_s']:.1f} | {t_b['decode_tok_s']:.1f} | {gain_a:.2f}× | {gain_b:.2f}× |"
            )
    return "\n".join(lines + quality) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_a", type=Path)
    parser.add_argument("gpu_b", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(json.loads(args.gpu_a.read_text()), json.loads(args.gpu_b.read_text()))
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
