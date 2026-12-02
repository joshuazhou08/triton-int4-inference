"""Make report tables and plots from the completed real-model evaluation."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/math221-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "report"


def main():
    data = json.loads((ROOT / "data/model_evaluation.json").read_text())
    if "finished_utc" not in data["metadata"]:
        raise RuntimeError("Evaluation incomplete; do not publish partial results")
    modes = data["modes"]
    names = {"fp16":"Original FP16", "decoded":"INT4 decoded", "triton":"INT4 Triton"}
    colors = ["#2563a6", "#278649", "#d87822"]
    rows = []
    for mode, label in names.items():
        d = modes[mode]
        rows.append({"mode": mode, "perplexity": d['quality']['perplexity'],
                     "top1_accuracy_percent": 100*d['quality']['next_token_accuracy'],
                     "payload_mib": d['memory']['tensor_payload_bytes']/2**20,
                     "generation_peak_allocated_mib": d['memory']['peak_generation_allocated_bytes']/2**20,
                     "prefill_ms": d['timing']['prefill_ms']['median'],
                     "decode_ms_per_token": d['timing']['decode_ms_per_token']['median'],
                     "generation_ms": d['timing']['total_ms']['median']})
    with (ROOT/'data/model_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    tex=[]
    for r in rows:
        tex.append(names[r['mode']]+" & "+" & ".join(f"{r[k]:.2f}" for k in
            ('perplexity','top1_accuracy_percent','payload_mib','decode_ms_per_token','generation_ms'))+r"\\")
    (ROOT/'data/model_rows.tex').write_text('\n'.join(tex)+'\n'+r'\bottomrule'+'\n')
    b,t=modes['fp16'],modes['triton']
    macro={
        'ModelTokens': f"{t['quality']['scored_tokens']:,}",
        'ModelLayers': str(len(t['replacements'])),
        'ModelFpPpl': f"{b['quality']['perplexity']:.2f}",
        'ModelIntPpl': f"{t['quality']['perplexity']:.2f}",
        'ModelPplIncrease': f"{100*(t['quality']['perplexity']/b['quality']['perplexity']-1):.1f}",
        'ModelAccuracyDrop': f"{100*(b['quality']['next_token_accuracy']-t['quality']['next_token_accuracy']):.2f}",
        'ModelPayloadReduction': f"{b['memory']['tensor_payload_bytes']/t['memory']['tensor_payload_bytes']:.3f}",
        'ModelGenerationSlowdown': f"{t['timing']['total_ms']['median']/b['timing']['total_ms']['median']:.2f}",
        'ModelDecodedAgreement': f"{100*t['quality']['top1_agreement_with_decoded']:.3f}",
        'ModelLogitError': f"{100*t['quality']['sampled_logits_relative_l2_vs_decoded']:.3f}",
        'ModelFpPeak': f"{b['memory']['peak_generation_allocated_bytes']/2**20:.2f}",
        'ModelIntPeak': f"{t['memory']['peak_generation_allocated_bytes']/2**20:.2f}",
    }
    (ROOT/'data/model_macros.tex').write_text('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in macro.items())+'\n')
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,key,title in zip(axes.flat,
            ('perplexity','top1_accuracy_percent','payload_mib','decode_ms_per_token'),
            ('Perplexity (lower is better)','Next-token accuracy (%)','Model tensor payload (MiB)','Cached decode (ms / token)')):
        values=[r[key] for r in rows]
        bars=ax.bar(list(names.values()),values,color=colors)
        ax.bar_label(bars,fmt='%.2f',padding=4)
        ax.set_title(title);ax.set_ylim(0,max(values)*1.22)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('SmolLM2-135M: WikiText-2 quality and batch-one inference')
    fig.savefig(ROOT/'figures/model_evaluation.pdf')
    fig.savefig(ROOT/'figures/model_evaluation.png',dpi=180)
    plt.close(fig)
    print(json.dumps(macro,indent=2))


if __name__=='__main__':
    main()
