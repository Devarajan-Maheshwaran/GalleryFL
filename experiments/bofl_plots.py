"""Render BOFL figures/table from the saved CSV and round trace only.

No smoothing, invented convergence points, resampling or favorable-run selection.
The optional README update touches only an explicitly marked results block.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

COLORS = ("#64748b", "#b7791f", "#287c70")
SHORT = ("FedLoRA-Naive", "FFA-LoRA", "BOFL")


def read_bundle(csv_path, trace_path):
    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    trace = json.loads(Path(trace_path).read_text())
    if len(rows) != 3 or len(trace["arms"]) != 3:
        raise ValueError("Expected exactly three ablation arms")
    for row, arm in zip(rows, trace["arms"]):
        for key, value in arm["metrics"].items():
            if value is None:
                if row[key] != "":
                    raise ValueError(f"Unexpected value for undefined {key}")
            elif isinstance(value, float):
                if not math.isclose(float(row[key]), value, rel_tol=5.1e-6, abs_tol=1e-14):
                    raise ValueError(f"CSV/trace disagree: {row['arm']} {key}")
            elif str(value) != row[key]:
                raise ValueError(f"CSV/trace disagree: {key}")
    return rows, trace


def markdown_table(rows):
    """Use the EXACT formatted CSV strings, not separately retyped results."""
    text = ["| Arm | Test acc. | Macro F1 | max E_cross | Noise ratio | Attack TPR | Honest FPR | Val. loss |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("arm", "test_accuracy", "test_macro_f1", "cross_term_error_frobenius", "effective_dp_noise_ratio",
            "attack_rejection_rate_tpr", "honest_false_rejection_rate_fpr", "final_val_loss")
    text.extend("| " + " | ".join(row[k] or "n/a" for k in keys) + " |" for row in rows)
    return "\n".join(text)


def update_readme(path, rows):
    path = Path(path)
    text = path.read_text()
    start, end = "<!-- BOFL_RESULTS_START -->", "<!-- BOFL_RESULTS_END -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError("README needs one ordered BOFL results marker pair")
    text = text[:text.index(start)+len(start)] + "\n\n" + markdown_table(rows) + "\n\n" + text[text.index(end):]
    path.write_text(text, encoding="utf-8")


def _save_svg(figure, path, metadata):
    """Canonicalize Matplotlib's trailing spaces; never alter plotted values."""
    figure.savefig(path, metadata=metadata)
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                    encoding="utf-8")


def render(csv_path, trace_path, output_dir):
    rows, trace = read_bundle(csv_path, trace_path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    import numpy as np

    output = Path(output_dir).resolve()
    root = Path(__file__).resolve().parents[1]
    for protected in (root / "server", root / "android"):
        if output == protected or protected in output.parents:
            raise ValueError("Plots never write into the Stage 1 implementation")
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
             "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": "#94a3b8", "text.color": "#24332d", "axes.labelcolor": "#334155",
             "xtick.color": "#475569", "ytick.color": "#475569", "svg.fonttype": "none",
             "svg.hashsalt": "galleryfl-bofl-v1", "savefig.facecolor": "white"}
    metadata = {"Date": None, "Creator": "GalleryFL: experiments.bofl_plots; measured CSV/JSON inputs",
                "Description": "Measured inputs: CSV SHA256=" + hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
                               + "; trace SHA256=" + hashlib.sha256(Path(trace_path).read_bytes()).hexdigest()}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.55), layout="constrained")
        for index, (row, arm) in enumerate(zip(rows, trace["arms"])):
            points = arm["rounds"]
            steps = [0] + [p["arrivals_processed"] for p in points]
            axes[0].plot(steps, [arm["initial_validation"]["loss"]]+[p["validation"]["loss"] for p in points], color=COLORS[index], label=SHORT[index], lw=1.7)
            axes[1].plot(steps, [arm["initial_test"]["macro_f1"]]+[p["test"]["macro_f1"] for p in points], color=COLORS[index], lw=1.7)
            # Every actual aggregation gap, on a common processed-arrival axis.
            # Baselines apply each arrival; BOFL applies one four-arrival buffer.
            axes[2].plot(steps[1:], [p["cross_term_error_frobenius"] for p in points], color=COLORS[index], lw=1.7)
        for ax in axes:
            ax.grid(axis="y", color="#e2e8f0", linewidth=.65)
            ax.set_xlabel("Processed arrivals (equal job budget)")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        axes[0].set(title="(a) Validation cross-entropy", ylabel="Loss (lower is better)")
        axes[0].legend(frameon=False, fontsize=8)
        all_f1 = [arm["initial_test"]["macro_f1"] for arm in trace["arms"]] + [r["test"]["macro_f1"] for arm in trace["arms"] for r in arm["rounds"]]
        axes[1].set(title="(b) Test macro F1 (detail)", ylabel="Macro F1 (higher is better)",
                    ylim=(max(0,min(all_f1)-.01), min(1,max(all_f1)+.01)))
        axes[2].set(title="(c) Factor-aggregation discrepancy", ylabel="Frobenius norm of E_cross")
        axes[2].set_yscale("symlog", linthresh=1e-12)
        axes[2].set_yticks([0,1e-12,1e-8,1e-4,.1], ["0","1e-12","1e-8","1e-4","0.1"])
        axes[2].axhline(1e-12, color="#cbd5e1", linewidth=.8, linestyle=":")
        axes[2].text(.03, .06, "Below 1e-12: numerical zero", transform=axes[2].transAxes, fontsize=8, color="#64748b")
        fig.suptitle(f"Controlled cached-feature study / seed {trace['config']['seed']} / baselines immediate; BOFL buffered", fontsize=11)
        _save_svg(fig, output / "bofl_convergence_and_crossterm.svg", metadata)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.7), layout="constrained")
        categories = [("Honest admitted", "#287c70"), ("Honest rejected", "#d4a658"),
                      ("Attack admitted", "#cbd5e1"), ("ALIE rejected", "#6b7fa3"),
                      ("Scaling rejected", "#a45b62"), ("Sign-flip rejected", "#8c78a8")]
        counts=[]
        for arm in trace["arms"]:
            events=arm["events"]
            counts.append([sum(e["attack"]=="honest" and e["accepted"] for e in events),
                           sum(e["attack"]=="honest" and not e["accepted"] for e in events),
                           sum(e["attack"]!="honest" and e["accepted"] for e in events),
                           *[sum(e["attack"]==kind and not e["accepted"] for e in events) for kind in ("alie","scaling","sign_flip")]])
        bottom=np.zeros(3)
        for i,(label,color) in enumerate(categories):
            values=np.asarray([c[i] for c in counts])
            legend_label = f"{label} (BOFL: {values[2]})" if i >= 2 else label
            axes[0].bar(np.arange(3), values, bottom=bottom, color=color, label=legend_label, width=.6)
            for j,value in enumerate(values):
                # Small attack segments are counted in the legend, not crowded
                # with overlapping numerals inside a five-update-high segment.
                if value >= 10:
                    axes[0].text(j,bottom[j]+value/2,str(value),ha="center",va="center",fontsize=7,
                                 color="white" if i in (0,3,4,5) else "#24332d")
            bottom+=values
        axes[0].set_xticks(np.arange(3), SHORT, fontsize=8)
        axes[0].set(title="(a) Actual arrival/admission counts", ylabel="Updates")
        axes[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0,1.0))
        axes[0].set_ylim(0, max(bottom)*1.5)

        types=("alie","scaling","sign_flip","honest")
        locations=np.arange(4)
        for i,arm in enumerate(trace["arms"]):
            rates=[]
            for kind in types:
                group=[e for e in arm["events"] if e["attack"]==kind]
                rates.append(sum(not e["accepted"] for e in group)/len(group) if group else np.nan)
            axes[1].bar(locations+(i-1)*.23, rates, width=.23, color=COLORS[i], label=SHORT[i])
        axes[1].set_xticks(locations, ("ALIE\nTPR", "Scaling\nTPR", "Sign-flip\nTPR", "Honest\nFPR"), fontsize=8)
        axes[1].set(title="(b) Rejection rates by true update type", ylabel="Rejected / arrived", ylim=(0,1.15))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))

        for i,arm in enumerate(trace["arms"]):
            lags=sorted(set(e["staleness"] for e in arm["events"]))
            measured=[np.mean([e["staleness_weight"] for e in arm["events"] if e["staleness"]==lag]) for lag in lags]
            axes[2].plot(lags, measured, marker="o", markersize=3, color=COLORS[i], label=SHORT[i], linewidth=1.5, linestyle=("--" if i==0 else "-"))
        axes[2].set(title="(c) Observed pre-gate lag weights", xlabel="Staleness (arm-specific server updates)", ylabel="w(tau)", ylim=(0,1.08))
        axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[2].legend(frameon=False, fontsize=8)
        for ax in axes:
            ax.grid(axis="y", color="#e2e8f0", linewidth=.65)
            ax.set_axisbelow(True)
        fig.suptitle("Gate diagnostics: synthetic attack labels score decisions; the gate cannot read those labels", fontsize=10)
        _save_svg(fig, output / "bofl_gate_diagnostics.svg", metadata)
        plt.close(fig)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--update-readme", type=Path)
    args=parser.parse_args()
    rows=render(args.results_dir/"bofl_ablation_metrics.csv", args.results_dir/"bofl_trace.json", args.assets_dir)
    if args.update_readme:
        update_readme(args.update_readme, rows)


if __name__ == "__main__":
    main()
