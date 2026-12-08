"""Fig02b: degradation curve (mean official WT Dice vs number of available modalities)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\code\yixuefenge")
CLEAN = ROOT / "消融实验/variants/paper/_innovation/_i3_design_census/men_labelmaps_clean50"
OUT = ROOT / "图表/Fig02_motivation"
(OUT / "exports").mkdir(parents=True, exist_ok=True)
MODELS = [("i3_combo", "Ours", "#d62728"), ("baseline_mednext", "MedNeXt-S", "#4c72b0"),
          ("hemis", "HeMIS-lite", "#55a868"), ("nnunet_v2", "nnU-Net v2", "#8172b3"),
          ("fedmepd", "FedMEPD", "#dd8452"), ("lwctrans", "LW-CTrans", "#8c8c8c")]


def by_level(model: str) -> dict[int, list[float]]:
    path = CLEAN / model / "official_scores" / "per_case_lesionwise.csv"
    if not path.is_file():
        return {}
    groups: dict[int, list[float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("tissue") != "WT" or row.get("error"):
                continue
            mask = row["mask"]
            if mask == "full":
                level = 4
            elif mask.startswith("missing"):
                level = 4 - int(mask[len("missing"):].split("_")[0])
            else:
                continue
            level = max(1, min(4, level))
            try:
                groups.setdefault(level, []).append(float(row["lesionwise_dice"]) * 100)
            except (TypeError, ValueError):
                continue
    return groups


def main() -> int:
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    levels = [4, 3, 2, 1]
    for model, name, color in MODELS:
        groups = by_level(model)
        if not groups:
            continue
        means = [float(np.mean(groups.get(level, [np.nan]))) for level in levels]
        ax.plot(levels, means, marker="o", markersize=3.6, linewidth=1.3, color=color, label=name)
        ax.annotate(f"{means[0]:.0f}", (levels[0], means[0]), textcoords="offset points",
                    xytext=(6, 2), fontsize=5.5, color=color)
        ax.annotate(f"{means[-1]:.0f}", (levels[-1], means[-1]), textcoords="offset points",
                    xytext=(-12, -8), fontsize=5.5, color=color)
    ax.set_xticks(levels)
    ax.set_xticklabels(["4", "3", "2", "1"])
    ax.set_xlabel("available modalities")
    ax.set_ylabel("WT lesion Dice (%)")
    ax.set_title("Robustness to missing modalities (149 cases)", fontsize=8)
    ax.legend(fontsize=5.6, frameon=False, ncol=2)
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(OUT / "exports" / "Fig02_degradation_curve.png", dpi=300)
    fig.savefig(OUT / "exports" / "Fig02_degradation_curve.pdf")
    print("saved", OUT / "exports/Fig02_degradation_curve.png")
    for model, name, _ in MODELS:
        groups = by_level(model)
        row = [round(float(np.mean(groups.get(level, [np.nan]))), 2) for level in levels]
        print(f"  {name:12s} " + "  ".join(f"{v:5.1f}" for v in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
