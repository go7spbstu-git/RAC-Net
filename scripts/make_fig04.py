"""Fig04: degradation grid across missing-modality levels (one case, three models)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(r"D:\code\yixuefenge")
CLEAN = ROOT / "消融实验/variants/paper/_innovation/_i3_design_census/men_labelmaps_clean50"
OUT = ROOT / "图表/Fig04_missing_levels"
(OUT / "exports").mkdir(parents=True, exist_ok=True)

CASE = "BraTS-MEN-00765-000"
CONFIGS = [("full", "4 modalities"), ("missing1_no_m0", "3 modalities"),
           ("missing2_no_m0_m1", "2 modalities"), ("missing3_only_m0", "1 modality")]
MODELS = [("i3_combo", "Ours"), ("baseline_mednext", "MedNeXt-S"), ("hemis", "HeMIS-lite")]


def dice_table(model: str) -> dict[tuple[str, str], float]:
    path = CLEAN / model / "official_scores" / "per_case_lesionwise.csv"
    table: dict[tuple[str, str], float] = {}
    if not path.is_file():
        return table
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("tissue") != "WT" or row.get("error"):
                continue
            try:
                table[(row["case_id"], row["mask"])] = float(row["lesionwise_dice"]) * 100
            except (TypeError, ValueError):
                continue
    return table


def main() -> int:
    dices = {model: dice_table(model) for model, _ in MODELS}
    data_dir = ROOT / "data" / "BraTS-MEN-Train" / CASE
    seg = np.asarray(nib.load(str(data_dir / f"{CASE}-seg.nii.gz")).dataobj)
    t1c = np.asarray(nib.load(str(data_dir / f"{CASE}-t1c.nii.gz")).dataobj)
    wt = np.isin(seg, (1, 2, 3))
    z = int(np.argmax(wt.sum(axis=(0, 1))))
    lo, hi = np.percentile(t1c[:, :, z], [1, 99])
    background = np.clip((t1c[:, :, z] - lo) / (hi - lo + 1e-6), 0, 1)

    fig, axes = plt.subplots(len(CONFIGS), len(MODELS), figsize=(4.6, 5.6))
    for r, (config, label) in enumerate(CONFIGS):
        for c, (model, name) in enumerate(MODELS):
            ax = axes[r, c]
            ax.imshow(np.rot90(background), cmap="gray")
            ax.contour(np.rot90(wt[:, :, z].astype(float)), levels=[0.5], colors="#ffd400",
                       linewidths=0.55)
            path = CLEAN / model / CASE / f"{config}.nii.gz"
            if path.is_file():
                pred = np.asarray(nib.load(str(path)).dataobj)
                ax.contour(np.rot90(np.isin(pred, (1, 2, 3))[:, :, z].astype(float)),
                           levels=[0.5], colors="#ff2d2d", linewidths=0.55)
            score = dices.get(model, {}).get((CASE, config))
            if score is not None:
                ax.text(0.03, 0.04, f"{score:.1f}", transform=ax.transAxes, fontsize=6,
                        color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=7.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "exports" / "Fig04_missing_levels.png", dpi=300)
    fig.savefig(OUT / "exports" / "Fig04_missing_levels.pdf")
    print("saved", OUT / "exports/Fig04_missing_levels.png")
    for model, name in MODELS:
        row = [dices.get(model, {}).get((CASE, cfg), float("nan")) for cfg, _ in CONFIGS]
        print(f"  {name:12s} " + "  ".join(f"{v:5.1f}" for v in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
