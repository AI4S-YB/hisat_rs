"""Render the README figure from the checked-in December 5 benchmark CSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter


HERE = Path(__file__).resolve().parent


def main():
    cases = {}
    with (HERE / "linux-benchmark-2026-12-05.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            case = cases.setdefault(row["id"], {"phase": row["phase"], "label": row["workload"]})
            case[row["implementation"]] = float(row["median_wall_s"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#172a45",
                         "axes.labelcolor": "#172a45", "xtick.color": "#3c5168", "ytick.color": "#172a45"})
    figure, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": (3, 5)})
    figure.subplots_adjust(left=0.36, right=0.96, top=0.80, bottom=0.18, hspace=0.37)
    figure.text(0.055, 0.94, "HISAT-RS on the same Linux host", fontsize=23, weight="bold")
    figure.text(0.056, 0.883, "December 5, 2026 frozen build · eight workloads · six scored rounds each",
                fontsize=11, color="#3c5168")

    for axis, phase in zip(axes, ("Index build", "Alignment")):
        subset = [case for case in cases.values() if case["phase"] == phase]
        y = list(range(len(subset)))
        axis.set_title(phase, loc="left", pad=8, fontsize=13, weight="bold")
        axis.set_yticks(y, [case["label"] for case in subset])
        axis.invert_yaxis()
        axis.set_xlim(0, 2.55)
        axis.xaxis.set_major_locator(MultipleLocator(0.5))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
        axis.grid(axis="x", color="#e3eaf1", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.axvline(1, linewidth=1.0, color="#53657f", linestyle="--", zorder=3)
        for side in axis.spines.values():
            side.set_visible(False)
        axis.tick_params(length=0, pad=7)
        for role, offset, shade, label in (("native-r1", -0.19, "#7895b7", "Native Rust R1"),
                                            ("rust-2026-12-05", 0.19, "#087f78", "Rust December 5 freeze")):
            ratios = [case[role] / case["pristine-cpp"] for case in subset]
            bars = axis.barh([position + offset for position in y], ratios, height=0.31, color=shade, label=label)
            for bar, ratio in zip(bars, ratios):
                label_x = 1.04 if 0.87 <= ratio < 1.0 else ratio + 0.04
                axis.text(label_x, bar.get_y() + bar.get_height() / 2, f"{ratio:.2f}×", va="center", fontsize=9)
    axes[-1].set_xlabel("Median wall time relative to pristine C++ · lower is faster", labelpad=9)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower right", frameon=False, ncol=2,
                  bbox_to_anchor=(0.965, 0.02), fontsize=10)
    figure.savefig(HERE / "linux-benchmark-2026-12-05.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
