"""Generate a taller, more compact academic DCM pipeline diagram (~2:1 aspect ratio) based on Sodo.pdf."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle


def draw_box(ax, x, y, w, h, title, sub="", fc="#FFFFFF", ec="#2D3748",
             tc="#1A202C", sc="#4A5568", lw=1.25, tfs=11.0, sfs=8.5, r=0.014):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    cx = x + w / 2
    if sub:
        ax.text(cx, y + h * 0.64, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tc, zorder=3)
        ax.text(cx, y + h * 0.27, sub, ha="center", va="center",
                fontsize=sfs, color=sc, zorder=3)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tc, linespacing=1.2, zorder=3)


def draw_arrow(ax, p1, p2, label="", lp=None, color="#2D3748", lw=1.3,
               rad=0.0, ls="-", lfs=8.8):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        lx, ly = lp if lp else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lfs,
                fontweight="bold", color=color,
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.95), zorder=5)


def draw_cluster(ax, cx, cy, rx, ry, dashed=False, ec="#2D3748", fc="#F7FAFC", seed=0):
    rng = np.random.default_rng(seed)
    c = Ellipse(
        (cx, cy), width=2 * rx, height=2 * ry,
        facecolor=fc, edgecolor=ec,
        linewidth=1.35 if dashed else 1.2,
        linestyle=(0, (3.5, 2.5)) if dashed else "-",
        zorder=3
    )
    ax.add_patch(c)
    if dashed:
        ax.scatter([cx], [cy], s=60, marker="*", color="#2B5B84", zorder=4)
    else:
        angles = rng.uniform(0, 2 * np.pi, 5)
        radii = rng.uniform(0.32, 0.70, 5)
        ax.scatter(cx + radii * rx * np.cos(angles),
                   cy + radii * ry * np.sin(angles),
                   s=14, color="#718096", zorder=4)
        ax.scatter([cx], [cy], s=60, marker="*", color="#1A202C", zorder=5)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_w, fig_h = 9.2, 4.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # -------------------------------------------------------------
    # 1. Left-Top: Data Stream strip
    # -------------------------------------------------------------
    ax.text(0.115, 0.905, "Luồng dữ liệu\n(Không Task ID)",
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            color="#2D3748", linespacing=1.22)

    r_prev = Rectangle((0.020, 0.65), 0.036, 0.145, facecolor="#E6F0F2",
                       edgecolor="#4A5568", linewidth=1.0, zorder=2)
    ax.add_patch(r_prev)
    ax.text(0.080, 0.722, "···", ha="center", va="center", fontsize=13,
            fontweight="bold", color="#4A5568")

    r_adj = Rectangle((0.102, 0.65), 0.034, 0.145, facecolor="#EDF2F7",
                      edgecolor="#4A5568", linewidth=1.0, zorder=2)
    ax.add_patch(r_adj)
    r_curr = Rectangle((0.142, 0.65), 0.044, 0.145, facecolor="#F6E5B5",
                       edgecolor="#8C6D1F", linewidth=1.35, zorder=3)
    ax.add_patch(r_curr)
    ax.text(0.164, 0.722, "$X_t$", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color="#5C4409", zorder=4)
    r_next = Rectangle((0.192, 0.65), 0.032, 0.145, facecolor="#EDF2F7",
                       edgecolor="#A0AEC0", linewidth=0.9, linestyle="--", zorder=2)
    ax.add_patch(r_next)

    # -------------------------------------------------------------
    # 2. Middle/Bottom Flow: KDM -> Assign & Expand (batch Eq. 10)
    # -------------------------------------------------------------
    draw_box(ax, 0.095, 0.27, 0.110, 0.21, "KDM", "$F_{\\mathrm{KDM}}$",
             fc="#FFFFFF", ec="#2D3748", tfs=11.0, sfs=8.8)

    draw_box(ax, 0.305, 0.27, 0.160, 0.21, "Assign", "Cắt tỉa nếu $> \\pi$",
             fc="#F4F7F9", ec="#2B5B84", tc="#1A365D", tfs=10.8, sfs=8.2)

    draw_box(ax, 0.515, 0.27, 0.160, 0.21, "Expand", "Tạo cụm mới từ $x^*$",
             fc="#F4F8F6", ec="#2C7A7B", tc="#1D4044", tfs=10.8, sfs=8.0)

    # -------------------------------------------------------------
    # 3. Top-Center/Right: Memory Box (clusters + MPP)
    # -------------------------------------------------------------
    mem_x, mem_y, mem_w, mem_h = 0.285, 0.59, 0.535, 0.30
    mem_box = FancyBboxPatch(
        (mem_x, mem_y), mem_w, mem_h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#FAFAFA", edgecolor="#2D3748", linewidth=1.25, zorder=2
    )
    ax.add_patch(mem_box)
    ax.text(0.365, 0.845, "Memory $\\mathcal{M}$", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#1A202C", zorder=3)

    # True circular cluster icons scaled to 9.2 x 4.4
    rx = 0.036
    ry = rx * (fig_w / fig_h)
    draw_cluster(ax, 0.355, 0.705, rx, ry, dashed=False, ec="#2B5B84", fc="#EDF2F7", seed=1)
    draw_cluster(ax, 0.445, 0.705, rx, ry, dashed=False, ec="#2D3748", fc="#EDF2F7", seed=2)
    ax.text(0.512, 0.705, "···", ha="center", va="center", fontsize=14,
            fontweight="bold", color="#4A5568", zorder=4)
    draw_cluster(ax, 0.582, 0.705, rx, ry, dashed=True, ec="#2C7A7B", fc="#E6FFFA", seed=3)

    # Compact MPP inside right end of Memory
    draw_box(ax, 0.658, 0.625, 0.145, 0.22, "MPP", "Cắt tỉa nếu $k > \\rho$",
             fc="#FFFFFF", ec="#4A5568", lw=1.0, tfs=9.8, sfs=8.0, r=0.010)

    # -------------------------------------------------------------
    # 4. Bottom-Right: Train (below right end of Memory -> makes whole shape compact & taller)
    # -------------------------------------------------------------
    draw_box(ax, 0.790, 0.24, 0.185, 0.25, "Train", "MLP / IDDPM",
             fc="#F7F8FA", ec="#2D3748", tfs=11.5, sfs=8.8)

    # -------------------------------------------------------------
    # 5. Arrows
    # -------------------------------------------------------------
    # X_t -> KDM
    draw_arrow(ax, (0.164, 0.642), (0.150, 0.488), color="#2D3748")

    # KDM -> Assign (remaining b-1 samples or <= lambda)
    draw_arrow(ax, (0.210, 0.375), (0.298, 0.375),
               label="Các mẫu\ncòn lại", lp=(0.254, 0.435), color="#2B5B84", lfs=7.8)

    # KDM -> Expand (if min d > lambda: isolate x*) curved underneath
    draw_arrow(ax, (0.150, 0.262), (0.595, 0.262),
               label="Nếu $\\min\\, d > \\lambda$ (mẫu $x^*$)", lp=(0.372, 0.098), color="#2C7A7B", rad=0.28, lfs=8.3)

    # Assign -> Existing cluster in Memory
    draw_arrow(ax, (0.355, 0.488), (0.355, 0.584), color="#2B5B84")

    # Expand -> New dashed cluster in Memory
    draw_arrow(ax, (0.582, 0.488), (0.582, 0.584), color="#2C7A7B")

    # Prototype feedback Memory -> KDM
    draw_arrow(ax, (0.280, 0.655), (0.208, 0.475),
               label="Prototype", lp=(0.232, 0.578), color="#718096", lw=1.05, ls="--", lfs=7.8)

    # Memory -> Train (Lấy mẫu ôn tập) routing cleanly from right of Memory down into Train
    ax.plot([0.825, 0.882, 0.882], [0.740, 0.740, 0.520],
            color="#2D3748", linewidth=1.3, zorder=4)
    draw_arrow(ax, (0.882, 0.545), (0.882, 0.498), color="#2D3748")
    ax.text(0.882, 0.625, "Lấy mẫu\nôn tập", ha="center", va="center", fontsize=8.4,
            fontweight="bold", color="#2D3748", linespacing=1.15,
            bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)

    out_path = Path("results/figures/dcm_pipeline_banner.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
