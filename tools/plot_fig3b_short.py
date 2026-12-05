"""Generate compact Fig. 3a and Fig. 3b (lambda=85) with explicit dataset/batch configs."""
import json
from pathlib import Path
import matplotlib.pyplot as plt


def plot_fig3a_short():
    with open("results/suite/full_report.json", encoding="utf-8") as f:
        pts = json.load(f)["ablation_lambda"]

    lams = [p["lambda"] for p in pts]
    clusters = [p["clusters"] for p in pts]
    accs = [p["acc"] * 100.0 for p in pts]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax1 = plt.subplots(figsize=(7.2, 2.8), dpi=300)
    fig.patch.set_facecolor("white")

    l1 = ax1.plot(lams, clusters, "o-", linewidth=2.0, markersize=5.5,
                  color="#2B5B84", label="Số cụm bộ nhớ")
    ax1.set_xlabel("Ngưỡng $\\lambda$", fontsize=9.2, color="#1A202C")
    ax1.set_ylabel("Số cụm", fontsize=9.2, fontweight="bold", color="#2B5B84")
    ax1.set_xticks(lams)
    ax1.set_yticks([4, 6, 8, 10, 12, 14, 15])
    ax1.set_ylim(3.0, 16.2)
    ax1.tick_params(axis="y", labelsize=8.4, colors="#2B5B84")
    ax1.tick_params(axis="x", labelsize=8.4, colors="#2D3748")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="#A0AEC0")
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    l2 = ax2.plot(lams, accs, "s--", linewidth=1.8, markersize=5.2,
                  color="#C05621", label="Accuracy (%)")
    ax2.set_ylabel("Accuracy (%)", fontsize=9.2, fontweight="bold", color="#C05621")
    ax2.set_ylim(41.0, 70.0)
    ax2.tick_params(axis="y", labelsize=8.4, colors="#C05621")
    ax2.spines["top"].set_visible(False)

    ax1.set_title("Độ nhạy ngưỡng λ (Split MNIST, b=10, ảnh 28×28, Seed 0) | W&B: zn8vjzt8, tlqmsp83",
                  fontsize=8.8, fontweight="bold", color="#1A202C", pad=7)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True,
               facecolor="white", edgecolor="#CBD5E0", fontsize=8.2)

    out_path = Path("results/figures/fig3a_lambda_sweep_short.png")
    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")


def plot_fig3b_lam85_short():
    with open("results/runs/dynamic_expansion_lam85/summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    tr = summary["runs"][0]["trace"]
    seen = [t + 1 for t in tr["task"]]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=300)
    fig.patch.set_facecolor("white")

    ax.step(tr["step"], tr["k"], where="post", linewidth=2.0,
            color="#2B5B84", label="Số cụm bộ nhớ (DCM)")
    ax.step(tr["step"], seen, where="post", linewidth=1.8, linestyle="--",
            color="#C05621", label="Số task thực tế (Oracle)")

    ax.set_xlabel("Bước huấn luyện $t_i$", fontsize=9.2, color="#1A202C")
    ax.set_ylabel("Số lượng", fontsize=9.2, color="#1A202C")
    ax.set_title("Mở rộng cụm động qua 5 task (Split MNIST, b=10, ảnh 28×28, λ=85) | W&B: zn8vjzt8",
                 fontsize=9.2, fontweight="bold", color="#1A202C", pad=6)

    ax.set_yticks([1, 2, 4, 6, 8, 10])
    ax.set_ylim(0.5, 10.6)
    ax.set_xlim(0, 6050)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#A0AEC0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.4, colors="#2D3748")
    ax.legend(loc="upper left", frameon=True, facecolor="white",
              edgecolor="#CBD5E0", fontsize=8.4)

    out_path = Path("results/figures/fig3b_dynamic_expansion_lam85_short.png")
    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    plot_fig3a_short()
    plot_fig3b_lam85_short()
