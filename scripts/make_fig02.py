"""Fig02: motivation. How missing modalities break a standard model, and how Ours recovers."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(r"D:\code\yixuefenge")
CLEAN = ROOT / "消融实验/variants/paper/_innovation/_i3_design_census/men_labelmaps_clean50"
OUT = ROOT / "图表/Fig02_motivation"
(OUT / "exports").mkdir(parents=True, exist_ok=True)

CASE = "BraTS-MEN-00765-000"
PANELS = [
    ("baseline_mednext", "full", "Baseline, 4 modalities"),
    ("baseline_mednext", "missing1_no_m0", "Baseline, 3 modalities"),
    ("baseline_mednext", "missing2_no_m0_m1", "Baseline, 2 modalities"),
    ("baseline_mednext", "missing3_only_m0", "Baseline, 1 modality"),
    ("i3_combo", "missing3_only_m0", "Ours, 1 modality"),
]


def dice_table(model: str) -> dict[tuple[str, str], float]:
    path = CLEAN / model / "official_scores" / "per_case_lesionwise.csv"
    table = {}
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
    dices = {m: dice_table(m) for m in ("baseline_mednext", "i3_combo")}
    data_dir = ROOT / "data" / "BraTS-MEN-Train" / CASE
    seg = np.asarray(nib.load(str(data_dir / f"{CASE}-seg.nii.gz")).dataobj)
    t1c = np.asarray(nib.load(str(data_dir / f"{CASE}-t1c.nii.gz")).dataobj)
    wt = np.isin(seg, (1, 2, 3))
    worst = np.isin(np.asarray(nib.load(str(CLEAN / "baseline_mednext" / CASE /
                                          "missing3_only_m0.nii.gz")).dataobj), (1, 2, 3))
    mismatch = (worst ^ wt).sum(axis=(0, 1))
    z = int(np.argmax(mismatch)) if mismatch.max() > 0 else int(np.argmax(wt.sum(axis=(0, 1))))
    lo, hi = np.percentile(t1c[:, :, z], [1, 99])
    background = np.clip((t1c[:, :, z] - lo) / (hi - lo + 1e-6), 0, 1)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(9.2, 2.4))
    for ax, (model, config, title) in zip(axes, PANELS):
        ax.imshow(np.rot90(background), cmap="gray")
        wt2d = np.rot90(wt[:, :, z])
        ax.contour(wt2d.astype(float), levels=[0.5], colors="#ffd400", linewidths=0.6)
        path = CLEAN / model / CASE / f"{config}.nii.gz"
        if not path.is_file():
            continue
        pred2d = np.rot90(np.isin(np.asarray(nib.load(str(path)).dataobj), (1, 2, 3))[:, :, z])
        ax.contour(pred2d.astype(float), levels=[0.5], colors="#ff2d2d", linewidths=0.6)
        score = dices.get(model, {}).get((CASE, config))
        if score is not None:
            ax.text(0.03, 0.04, f"{score:.1f}", transform=ax.transAxes, fontsize=6.5,
                    color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.6))
        ax.set_title(title, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "exports" / "Fig02_motivation.png", dpi=300)
    fig.savefig(OUT / "exports" / "Fig02_motivation.pdf")
    print("saved", OUT / "exports/Fig02_motivation.png")
    for model, config, title in PANELS:
        print(f"  {title:26s} {dices.get(model, {}).get((CASE, config), float('nan')):5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
