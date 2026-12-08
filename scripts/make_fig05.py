"""Fig05: three orthogonal views plus 3D surface, GT vs Ours vs baseline."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import FancyArrowPatch
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "labelmaps"
OUT = ROOT / "reproduced_figures"
OUT.mkdir(parents=True, exist_ok=True)

CASE = "BraTS-MEN-00400-000"
ROWS = [("Ground truth", None, "#ffd400"),
        ("Ours (I1+I2+I3)", "i3_combo", "#ff2d2d"),
        ("MedNeXt-S", "baseline_mednext", "#00e5ff")]


def main() -> int:
    data_dir = ROOT / "data" / "cases" / CASE
    seg = np.asarray(nib.load(str(data_dir / f"{CASE}-seg.nii.gz")).dataobj)
    t1c = np.asarray(nib.load(str(data_dir / f"{CASE}-t1c.nii.gz")).dataobj)
    wt = np.isin(seg, (1, 2, 3))
    idx = np.argwhere(wt)
    center = idx.mean(axis=0).astype(int)
    z, y, x = int(center[2]), int(center[1]), int(center[0])

    fig = plt.figure(figsize=(7.2, 3.4))
    for r, (name, model, color) in enumerate(ROWS):
        pred = None
        if model:
            path = CLEAN / model / CASE / "full.nii.gz"
            pred = np.isin(np.asarray(nib.load(str(path)).dataobj), (1, 2, 3)) if path.is_file() else None
        for c, (view, image2d, mask2d, pred2d) in enumerate((
                ("axial", t1c[:, :, z], wt[:, :, z], None if pred is None else pred[:, :, z]),
                ("sagittal", t1c[x, :, :], wt[x, :, :], None if pred is None else pred[x, :, :]),
                ("coronal", t1c[:, y, :], wt[:, y, :], None if pred is None else pred[:, y, :]))):
            ax = fig.add_subplot(len(ROWS), 4, r * 4 + c + 1)
            lo, hi = np.percentile(image2d, [1, 99])
            ax.imshow(np.rot90(np.clip((image2d - lo) / (hi - lo + 1e-6), 0, 1)), cmap="gray")
            ax.contour(np.rot90(mask2d.astype(float)), levels=[0.5], colors="#ffd400",
                       linewidths=0.55)
            if pred2d is not None:
                ax.contour(np.rot90(pred2d.astype(float)), levels=[0.5], colors=color,
                           linewidths=0.55)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(view, fontsize=7.5)
            if c == 0:
                ax.set_ylabel(name, fontsize=7)
        ax3d = fig.add_subplot(len(ROWS), 4, r * 4 + 4, projection="3d")
        surface = wt if pred is None else pred
        if surface.sum() > 0:
            verts, faces, _, _ = measure.marching_cubes(surface.astype(np.float32), level=0.5,
                                                        step_size=3)
            ax3d.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2], color=color,
                              linewidth=0.05, alpha=0.9)
        ax3d.set_axis_off()
        if r == 0:
            ax3d.set_title("3D surface", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "Fig05_three_views.png", dpi=300)
    fig.savefig(OUT / "Fig05_three_views.pdf")
    print("saved", OUT / "Fig05_three_views.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
