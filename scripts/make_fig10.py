"""Fig10: failure-case analysis (tiny lesions). GT vs Ours vs baseline with volumes."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
from scipy import ndimage
import numpy as np

ROOT = Path(r"D:\code\yixuefenge")
CLEAN = ROOT / "消融实验/variants/paper/_innovation/_i3_design_census/men_labelmaps_clean50"
OUT = ROOT / "图表/Fig10_failure_cases"
(OUT / "exports").mkdir(parents=True, exist_ok=True)

CASES = ["BraTS-MEN-00698-000", "BraTS-MEN-00506-000", "BraTS-MEN-00155-000"]
MODELS = [("i3_combo", "Ours", "#ff2d2d"), ("baseline_mednext", "MedNeXt-S", "#00e5ff")]


def dice_table(model: str) -> dict[str, float]:
    path = CLEAN / model / "official_scores" / "per_case_lesionwise.csv"
    table: dict[str, list[float]] = {}
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("tissue") != "WT" or row.get("error") or row["mask"] != "full":
                continue
            try:
                table.setdefault(row["case_id"], []).append(float(row["lesionwise_dice"]))
            except (TypeError, ValueError):
                continue
    return {case: float(np.mean(values)) * 100 for case, values in table.items() if values}


def main() -> int:
    dices = {model: dice_table(model) for model, _, _ in MODELS}
    fig, axes = plt.subplots(2, len(CASES), figsize=(7.2, 3.4))
    for c, case in enumerate(CASES):
        data_dir = ROOT / "data" / "BraTS-MEN-Train" / case
        seg = np.asarray(nib.load(str(data_dir / f"{case}-seg.nii.gz")).dataobj)
        t1c = np.asarray(nib.load(str(data_dir / f"{case}-t1c.nii.gz")).dataobj)
        wt = np.isin(seg, (1, 2, 3))
        import numpy as _np
        best, best_size = 0, -1
        for zz in range(wt.shape[2]):
            lab, n = ndimage.label(wt[:, :, zz])
            if n:
                size = int(_np.bincount(lab.ravel())[1:].max())
                if size > best_size:
                    best, best_size = zz, size
        z = best if best_size > 0 else int(_np.argmax(wt.sum(axis=(0, 1))))
        lo, hi = np.percentile(t1c[:, :, z], [1, 99])
        background = np.clip((t1c[:, :, z] - lo) / (hi - lo + 1e-6), 0, 1)
        volume = int(wt.sum())
        for r, (model, name, color) in enumerate(MODELS):
            ax = axes[r, c]
            ax.imshow(np.rot90(background), cmap="gray")
            ax.contour(np.rot90(wt[:, :, z].astype(float)), levels=[0.5], colors="#ffd400",
                       linewidths=0.6)
            path = CLEAN / model / case / "full.nii.gz"
            if path.is_file():
                pred = np.isin(np.asarray(nib.load(str(path)).dataobj), (1, 2, 3))
                ax.contour(np.rot90(pred[:, :, z].astype(float)), levels=[0.5], colors=color,
                           linewidths=0.6)
            score = dices.get(model, {}).get(case)
            if score is not None:
                ax.text(0.03, 0.04, f"Dice {score:.1f}", transform=ax.transAxes, fontsize=6,
                        color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.6))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{case.replace('BraTS-MEN-', '')}\nGT volume {volume} voxels",
                             fontsize=6.8)
            if c == 0:
                ax.set_ylabel(name, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "exports" / "Fig10_failure_cases.png", dpi=300)
    fig.savefig(OUT / "exports" / "Fig10_failure_cases.pdf")
    print("saved", OUT / "exports/Fig10_failure_cases.png")
    for model, name, _ in MODELS:
        row = [dices.get(model, {}).get(case, float("nan")) for case in CASES]
        print(f"  {name:10s} " + "  ".join(f"{v:5.1f}" for v in row))
    for case in CASES:
        seg = np.asarray(nib.load(str(ROOT / "data/BraTS-MEN-Train" / case / f"{case}-seg.nii.gz")).dataobj)
        print(f"  {case} GT WT voxels = {int(np.isin(seg, (1, 2, 3)).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
