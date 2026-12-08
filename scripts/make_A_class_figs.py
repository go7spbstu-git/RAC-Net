"""A-class statistical figures: Fig06/07/08/09/13 (data already computed)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "architecture"
FIGS = ROOT / "reproduced_figures"
REPORT = json.loads((RUNS / "report_data.json").read_text(encoding="utf-8"))
BUNDLE = json.loads((RUNS / "metrics_bundle.json").read_text(encoding="utf-8"))
BLUE, RED, GREEN, ORANGE, GREY = "#4c72b0", "#d62728", "#55a868", "#dd8452", "#8c8c8c"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
ORDER = ["baseline", "I1", "I1+I2", "I3 only", "I1+I3", "I1+I2+I3"]
SHORT = {"baseline": "MedNeXt", "I1": "I1", "I1+I2": "I1+I2", "I3 only": "I3",
         "I1+I3": "I1+I3", "I1+I2+I3": "Full"}


def save(fig, name):
    out = FIGS
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}{'.' + ext}", dpi=300)
    plt.close(fig)


def fig06():
    men = REPORT["men"]
    msd = REPORT["msd"]
    labels = [SHORT[k] for k in ORDER]
    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    vals = [men[k]["WT"]["dice"] for k in ORDER]
    axes[0].bar(x, vals, color=BLUE, width=0.62)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.15, f"{v:.1f}", ha="center", fontsize=6)
    axes[0].set_ylim(46, 61)
    axes[0].set_ylabel("WT lesion Dice (%)")
    axes[0].set_title("(a) BraTS2023-MEN, official metric", fontsize=8)
    vals_m = [msd[k]["mean15"]["arg"] for k in ORDER if k in msd]
    labs_m = [SHORT[k] for k in ORDER if k in msd]
    axes[1].bar(np.arange(len(vals_m)), vals_m, color=GREEN, width=0.62)
    for i, v in enumerate(vals_m):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=6)
    axes[1].set_ylim(66.5, 72.5)
    axes[1].set_ylabel("Arg Dice (%)")
    axes[1].set_title("(b) MSD Task01, 15-mask mean", fontsize=8)
    for ax, labs in ((axes[0], labels), (axes[1], labs_m)):
        ax.set_xticks(np.arange(len(labs)))
        ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=7)
    fig.tight_layout()
    save(fig, "Fig06_ablation")


def fig07():
    keys = ["R1-A", "R1-B", "R2-A", "R2-B", "R3-A", "R3-B"]
    dice = [BUNDLE["men"][k]["WT"]["dice"] for k in keys]
    nll = [BUNDLE["nll"][k]["nll"] * 1000 for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(len(keys))
    axes[0].bar(x, dice, color=RED, width=0.6)
    axes[0].axhline(58.21, color="#333333", linestyle="--", linewidth=0.9, label="Ours 58.21")
    for i, v in enumerate(dice):
        axes[0].text(i, v + 0.12, f"{v:.1f}", ha="center", fontsize=6)
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    axes[0].set_ylim(52, 60)
    axes[0].set_ylabel("WT lesion Dice (%)")
    axes[0].set_title("(a) replacement vs Ours (MEN)", fontsize=8)
    axes[1].bar(x, nll, color=ORANGE, width=0.6)
    axes[1].axhline(20.98, color="#333333", linestyle="--", linewidth=0.9, label="Ours 20.98")
    for i, v in enumerate(nll):
        axes[1].text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=6)
    axes[1].legend(fontsize=6, frameon=False, loc="upper left")
    axes[1].set_ylim(19, 30)
    axes[1].set_ylabel("NLL (×1e-3)")
    axes[1].set_title("(b) calibration (lower is better)", fontsize=8)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=20, ha="right", fontsize=7)
    fig.tight_layout()
    save(fig, "Fig07_replacement")


def fig08():
    keys = ["R1-A", "R1-B", "R2-A", "R2-B", "R3-A", "R3-B"]
    comp = [BUNDLE["components"]["replacements"][k]["mean_components"] for k in keys]
    nll = [BUNDLE["nll"][k]["nll"] * 1000 for k in keys]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(comp, nll, s=42, color=RED, zorder=3, label="replacement")
    ax.scatter([6.93], [20.98], marker="*", s=140, color=BLUE, zorder=4, label="Ours")
    offsets = {"R1-A": (-22, 8), "R1-B": (8, 10), "R2-A": (10, -12),
               "R2-B": (8, 4), "R3-A": (-30, -10), "R3-B": (10, 6)}
    for k, xv, yv in zip(keys, comp, nll):
        ax.annotate(k, (xv, yv), textcoords="offset points", xytext=offsets[k],
                    fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
    ax.set_xlabel("mean connected components (↓ better)")
    ax.set_ylabel("NLL (×1e-3, ↓ better)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save(fig, "Fig08_calibration_components")


def fig09():
    rows = list(csv.DictReader((RUNS / "efficiency_measured.csv").open(encoding="utf-8")))
    names = [r["model"].replace("Ours ", "Ours ") for r in rows]
    params = [float(r["param_m"]) for r in rows]
    gflops = [float(r["gflops"]) for r in rows]
    colors = [BLUE if n.startswith("Ours") else GREY for n in names]
    order = np.argsort(params)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, vals, title, unit in ((axes[0], params, "(a) parameters", "M"),
                                  (axes[1], gflops, "(b) inference cost @ 96³", "GFLOPs")):
        y = np.arange(len(order))
        ax.barh(y, [vals[i] for i in order], color=[colors[i] for i in order], height=0.66)
        ax.set_yticks(y)
        ax.set_yticklabels([names[i] for i in order], fontsize=6.5)
        ax.set_xlabel(unit)
        ax.set_title(title, fontsize=8)
        for yi, i in enumerate(order):
            ax.text(vals[i] * 1.02, yi, f"{vals[i]:.2f}" if unit == "M" else f"{vals[i]:.1f}",
                    va="center", fontsize=5.8)
        ax.set_xlim(0, max(vals) * 1.20)
    fig.tight_layout()
    save(fig, "Fig09_efficiency")



def main() -> int:
    fig06()
    fig07()
    fig08()
    fig09()
    print("done:", ", ".join(sorted(p.name for p in FIGS.glob("Fig*")) if False else
                             ["Fig06", "Fig07", "Fig08", "Fig09", "Fig13"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
