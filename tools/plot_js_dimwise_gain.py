"""Plot 2-panel comparison of KDM JS distance matrices: JS Exact (saturated ln 2) vs JS Dimwise."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import Preprocess, class_splits, load_raw  # noqa: E402
from src.memory import JensenShannonKDM, MemoryCluster, SquaredErrorKDM  # noqa: E402


def compute_medoid_matrices():
    raw = load_raw("mnist", train=True)
    pre = Preprocess(None, None, "01", True)
    se = SquaredErrorKDM()
    js_ex = JensenShannonKDM(t_star=100, mode="exact")
    js_dw = JensenShannonKDM(t_star=100, mode="dimwise")

    g = torch.Generator().manual_seed(0)
    protos = []
    for classes in class_splits(10, 5):
        idx = torch.isin(raw.labels, torch.tensor(classes)).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)[:128]]
        x = pre(raw.images[idx])
        protos.append(x[MemoryCluster.find_medoid_index(x, se)])
    P = torch.stack(protos)

    return js_ex.pairwise(P, P).numpy(), js_dw.pairwise(P, P).numpy()


def draw_heatmap(ax, mat, title, cmap, vmin, vmax, fmt, text_dark_thresh):
    ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    n = mat.shape[0]
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            if i == j:
                txt, col = "0", "#4A5568"
            else:
                txt = format(val, fmt)
                col = "white" if val > text_dark_thresh else "#1A202C"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color=col)
    ticks = np.arange(n)
    labels = [f"T{i}" for i in range(n)]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_title(title, fontsize=9.6, fontweight="bold", color="#1A202C", pad=7)


def main():
    mat_ex, mat_dw = compute_medoid_matrices()

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.5), dpi=300)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Cải thiện thước đo JS Dimwise: Phá ngưỡng bão hòa ln 2",
        fontsize=10.8, fontweight="bold", color="#1A202C", y=0.975
    )
    fig.text(
        0.5, 0.902,
        "Split MNIST (5 task medoids T0–T4, ảnh 28×28, 784 chiều, t*=100)",
        ha="center", va="center", fontsize=7.8, color="#4A5568"
    )

    draw_heatmap(ax1, mat_ex, "(a) JS Exact: Bão hòa ở 0.693",
                 cmap="Reds", vmin=0.0, vmax=0.72, fmt=".3f", text_dark_thresh=0.35)
    ax1.set_xlabel("Toàn bộ cặp khác task = ln 2", fontsize=8.4, color="#9B2C2C", fontweight="bold")

    draw_heatmap(ax2, mat_dw, "(b) JS Dimwise: 0.034–0.063",
                 cmap="Blues", vmin=0.0, vmax=0.070, fmt=".3f", text_dark_thresh=0.045)
    ax2.set_xlabel("Hết kẹt trần, đo được độ xa", fontsize=8.4, color="#2B5B84", fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.875], w_pad=1.8)
    out = Path("results/figures/js_dimwise_improvement.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {out.resolve()}")


if __name__ == "__main__":
    main()
