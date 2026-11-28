"""Render the coordination and transfer figure from the saved benchmark."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def figure(summary: Path, output: Path) -> None:
    results = json.loads(summary.read_text(encoding="utf-8"))["reports"]
    dimensions = ("2d", "3d")
    palette = {"2d": "#1167a0", "3d": "#9d430d"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    positions = [3, 2, 1, 0]
    labels = []
    for dimension in dimensions:
        split = results[dimension]["conditions"]["nominal/nominal"]["joint_vs_independent_by_start"]
        for label, key in (
            ("Same start", "forced_colocated"), ("Independent starts", "independent_start_draw")
        ):
            labels.append(f"{dimension.upper()} · {label}")
            n = len(labels) - 1
            score = split[key]
            point = 1000 * score["mean_improvement"]
            low, high = [1000 * value for value in score["percentile_95_interval"]]
            left.errorbar(
                point, positions[n], xerr=[[point - low], [high - point]],
                color=palette[dimension], marker="o", capsize=4, lw=2,
            )
    left.axvline(0, color="#454f58", ls="--", lw=1)
    left.set_yticks(positions, labels)
    left.set_ylim(-0.55, 3.55)
    left.set_xlabel("Loss reduction from joint actions (×10⁻³)")
    left.set_title("Coordination in the nominal field", loc="left", weight="bold", pad=13)
    left.grid(axis="x", color="#dce3ea", lw=0.8)

    labels = []
    for dimension in dimensions:
        conditions = results[dimension]["conditions"]
        for world in ("nominal", "shifted"):
            labels.append(f"{dimension.upper()} · {world.capitalize()}")
            n = len(labels) - 1
            nominal = conditions[f"{world}/nominal"]["means"]["joint"]["objective"]
            expanded = conditions[f"{world}/expanded"]["means"]["joint"]["objective"]
            y = positions[n]
            right.plot([nominal, expanded], [y, y], color="#a5b1bd", lw=2)
            right.scatter(nominal, y, color="#1167a0", s=48, label="Nominal training" if n == 0 else None, zorder=3)
            right.scatter(expanded, y, color="#9d430d", s=48, label="Shifted training" if n == 0 else None, zorder=3)
    right.set_yticks(positions, labels)
    right.set_ylim(-0.55, 3.55)
    right.set_xscale("log")
    right.set_xlabel("Joint policy loss (log scale, lower is better)")
    right.set_title("Training representation and field shift", loc="left", weight="bold", pad=13)
    right.legend(loc="best", frameon=False)
    right.grid(axis="x", color="#dce3ea", lw=0.8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figure(args.summary, args.output)


if __name__ == "__main__":
    main()
