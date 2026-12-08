"""Fig03: multi-model qualitative comparison on three MEN cases (full-modality input)."""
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
OUT = ROOT / "图表/Fig03_qualitative"
(OUT / "exports").mkdir(parents=True, exist_ok=True)

CASES = ["BraTS-MEN-00400-000", "BraTS-MEN-00324-000", "BraTS-MEN-01237-000"]
MODELS = [("i3_combo", "Ours"), ("baseline_mednext", "MedNeXt-S"), ("hemis", "HeMIS-lite"),
          ("nnunet_v2", "nnU-Net v2"), ("fedmepd", "FedMEPD"), ("lwctrans", "LW-CTrans")]


def dice_table(model: str) -> dict[str, float]:
    path = CLEAN / model / "official_scores" / "per_case_lesionwise.csv"
    table: dict[str, list[float]] = {}
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("tissue") != "WT" or row.get("error"):
                continue
            try:
                table.setdefault(row["case_id"], []).append(float(row["lesionwise_dice"]))
            except (TypeError, ValueError):
                continue
    return {case: float(np.mean(values)) * 100 for case, values in table.items() if values}


def main() -> int:
    dices = {model: dice_table(model) for model, _ in MODELS}
    fig, axes = plt.subplots(len(CASES), len(MODELS), figsize=(8.6, 4.4))
    for r, case in enumerate(CASES):
        data_dir = ROOT / "data" / "BraTS-MEN-Train" / case
        seg = np.asarray(nib.load(str(data_dir / f"{case}-seg.nii.gz")).dataobj)
        t1c = np.asarray(nib.load(str(data_dir / f"{case}-t1c.nii.gz")).dataobj)
        wt = np.isin(seg, (1, 2, 3))
        z = int(np.argmax(wt.sum(axis=(0, 1))))
        lo, hi = np.percentile(t1c[:, :, z], [1, 99])
        background = np.clip((t1c[:, :, z] - lo) / (hi - lo + 1e-6), 0, 1)
        for c, (model, label) in enumerate(MODELS):
            ax = axes[r, c]
            ax.imshow(np.rot90(background), cmap="gray")
            ax.contour(np.rot90(wt[:, :, z].astype(float)), levels=[0.5], colors="#ffd400",
                       linewidths=0.55)
            pred_path = CLEAN / model / case / "full.nii.gz"
            score = dices.get(model, {}).get(case)
            if pred_path.is_file():
                pred = np.asarray(nib.load(str(pred_path)).dataobj)
                ax.contour(np.rot90(np.isin(pred, (1, 2, 3))[:, :, z].astype(float)), levels=[0.5],
                           colors="#ff2d2d", linewidths=0.55)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=7.5)
            if pred_path.is_file():
                pred2d = np.isin(pred, (1, 2, 3))[:, :, z]
                fp = pred2d & ~wt[:, :, z]
                labelled, count = ndimage.label(fp)
                if count:
                    sizes = ndimage.sum(fp, labelled, range(1, count + 1))
                    biggest = int(np.argmax(sizes)) + 1
                    if sizes[biggest - 1] >= 25:
                        ys, xs = np.where(labelled == biggest)
                        import matplotlib.patches as mpatches
                        ax.add_patch(mpatches.Rectangle((xs.min() - 4, ys.min() - 4),
                                                        xs.max() - xs.min() + 8,
                                                        ys.max() - ys.min() + 8,
                                                        fill=False, edgecolor="#00e5ff",
                                                        linewidth=0.9, linestyle="--"))
            if score is not None:
                ax.text(0.03, 0.04, f"{score:.1f}", transform=ax.transAxes, fontsize=6,
                        color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55))
        axes[r, 0].set_ylabel(case.replace("BraTS-MEN-", ""), fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "exports" / "Fig03_qualitative.png", dpi=300)
    fig.savefig(OUT / "exports" / "Fig03_qualitative.pdf")
    print("saved", OUT / "exports/Fig03_qualitative.png")
    for model, label in MODELS:
        values = [dices.get(model, {}).get(c, float("nan")) for c in CASES]
        print(f"  {label:12s} " + "  ".join(f"{v:5.1f}" for v in values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
