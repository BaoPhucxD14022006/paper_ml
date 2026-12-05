"""Generate compact 10:5 (2:1 horizontal) poster charts with 3-seed averages and explicit configs."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mean_label_hist(summary_path: str) -> np.ndarray:
    runs = load_json(summary_path)["runs"]
    hists = [np.sum(r["cluster_label_hist"], axis=0) for r in runs]
    return np.mean(hists, axis=0)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.8, colors="#2D3748")
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#A0AEC0", zorder=0)


def plot_weakness_1(report: dict):
    import statistics

    tbl = report["classification_table4"]
    abl = report["ablation_contradictions"]

    # Read strictly from original slide/repo results (Nov 2026)
    q_s0 = load_json("results/runs/dcm_se_lam75_quantile/summary.json")["acc_mean"]
    q_s1 = load_json(".wandb_cache/wandb/run-20261121_230216-az3q8kaw/files/wandb-summary.json")["eval/acc"]
    q_s2 = load_json(".wandb_cache/wandb/run-20261121_230347-p6jufsil/files/wandb-summary.json")["eval/acc"]
    q_vals = [q_s0, q_s1, q_s2]
    q_mean, q_std = statistics.mean(q_vals), statistics.stdev(q_vals)

    methods = ["farthest\n(Eq. 12)", "nearest\n(Lời văn)", "quantile\n(Đề xuất)", "Reservoir\n(Chuẩn)"]
    means = np.array([
        abl["eq12_farthest_printed"]["acc_mean"],
        abl["eq12_nearest_text"]["acc_mean"],
        q_mean,
        tbl["reservoir"]["acc_mean"],
    ]) * 100.0
    stds = np.array([
        abl["eq12_farthest_printed"]["acc_std"],
        abl["eq12_nearest_text"]["acc_std"],
        q_std,
        tbl["reservoir"]["acc_std"],
    ]) * 100.0
    colors = ["#C53030", "#DD6B20", "#2C7A7B", "#4A5568"]
    drop_pct = means[0] - means[3]

    # Original Seed 0 memory class distributions from results/runs/dcm_se_lam75_*
    h_far = np.sum(load_json("results/runs/dcm_se_lam75_farthest/summary.json")["runs"][0]["cluster_label_hist"], axis=0)
    h_nea = np.sum(load_json("results/runs/dcm_se_lam75_nearest/summary.json")["runs"][0]["cluster_label_hist"], axis=0)
    h_qua = np.sum(load_json("results/runs/dcm_se_lam75_quantile/summary.json")["runs"][0]["cluster_label_hist"], axis=0)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.9), dpi=300,
                                   gridspec_kw={"width_ratios": [1.0, 1.2]})
    fig.patch.set_facecolor("white")

    fig.suptitle("Điểm yếu 1: Lỗi cắt tỉa Eq. 12 — mất cân bằng lớp & tụt Accuracy",
                 fontsize=10.6, fontweight="bold", color="#1A202C", y=0.975)
    fig.text(0.5, 0.908,
             "Split MNIST (b=10, ảnh 28×28, π=128, λ=75, 3 seeds) | W&B: nflmy56o, 79w7rurp, hjm9ukiw, az3q8kaw, p6jufsil, afah4950",
             ha="center", va="center", fontsize=7.6, color="#4A5568")

    # Panel (a): Accuracy
    x = np.arange(len(methods))
    bars = ax1.bar(x, means, yerr=stds, capsize=3.5, width=0.56, color=colors,
                   edgecolor="#2D3748", linewidth=0.85,
                   error_kw={"ecolor": "#1A202C", "elinewidth": 1.1}, zorder=3)
    ax1.axhline(means[3], color="#4A5568", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    for idx, (bar, m, s) in enumerate(zip(bars, means, stds)):
        col = "#9B2C2C" if idx in (0, 1) else "#1A202C"
        ax1.text(bar.get_x() + bar.get_width() / 2, m + s + 1.8,
                 f"{m:.1f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=col, zorder=4)

    ax1.annotate(f"{drop_pct:.1f}%", xy=(0.0, means[0] + stds[0] + 10), xytext=(0.15, 86.0),
                 ha="center", va="center", fontsize=8.6, fontweight="bold", color="#9B2C2C",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec="#FC8181", lw=0.9), zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.2)
    ax1.set_ylabel("Accuracy (%)", fontsize=9.0, color="#1A202C")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Accuracy (TB 3 seeds)", fontsize=9.4, fontweight="bold", color="#1A202C", pad=5)
    style_axes(ax1)

    # Panel (b): Original Seed 0 per-digit counts
    digits = np.arange(10)
    w = 0.27
    ax2.axvspan(0.5, 3.5, color="#FED7D7", alpha=0.38, zorder=1)
    ax2.bar(digits - w, h_far, width=w, color="#C53030", edgecolor="#2D3748",
            linewidth=0.55, label="farthest (Eq. 12)", zorder=3)
    ax2.bar(digits, h_nea, width=w, color="#DD6B20", edgecolor="#2D3748",
            linewidth=0.55, label="nearest (Lời văn)", zorder=3)
    ax2.bar(digits + w, h_qua, width=w, color="#2C7A7B", edgecolor="#2D3748",
            linewidth=0.55, label="quantile (Đề xuất)", zorder=3)

    ax2.annotate("Lớp 1 & 3 tụt về\n0–2 mẫu (Seed 0)",
                 xy=(1.0, 22), xytext=(3.6, 410),
                 ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9B2C2C",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FC8181", lw=0.9), zorder=5)
    ax2.annotate("", xy=(3.0, 22), xytext=(3.55, 365),
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.1), zorder=5)

    ax2.set_xticks(digits)
    ax2.set_xticklabels([str(d) for d in digits], fontsize=8.6)
    ax2.set_xlabel("Chữ số (0–9)", fontsize=8.8, color="#1A202C")
    ax2.set_ylabel("Số mẫu (Seed 0)", fontsize=8.8, color="#1A202C")
    ax2.set_ylim(0, 720)
    ax2.set_title("(b) Phân bố lớp trong bộ nhớ (Seed 0)", fontsize=9.4, fontweight="bold", color="#1A202C", pad=5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.5)
    style_axes(ax2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.895], w_pad=2.3)
    out = Path("results/figures/weakness1_eq12_pruning.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {out.resolve()}")


def plot_weakness_2(report: dict):
    tbl = report["classification_table4"]
    s_dim06 = load_json("results/runs/dcm_js_dimwise_lam006/cls_mnist/summary.json")

    methods = [
        "DCM-SE\n(λ=75)",
        "JS Exact\n(λ=0.5)",
        "JS Dim\n(λ=0.06)",
    ]
    accs = np.array([
        tbl["dcm_se_lam75"]["acc_mean"],
        tbl["dcm_js_exact"]["acc_mean"],
        s_dim06["acc_mean"],
    ]) * 100.0
    stds = np.array([
        tbl["dcm_se_lam75"]["acc_std"],
        tbl["dcm_js_exact"]["acc_std"],
        s_dim06["acc_std"],
    ]) * 100.0
    mems = np.array([
        tbl["dcm_se_lam75"]["mem_size_mean"],
        tbl["dcm_js_exact"]["mem_size_mean"],
        s_dim06["final_mem_size_mean"],
    ])

    h_ex = mean_label_hist("results/runs/dcm_js_exact/summary.json")
    h_dim06 = mean_label_hist("results/runs/dcm_js_dimwise_lam006/cls_mnist/summary.json")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.9), dpi=300,
                                   gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    fig.suptitle("Điểm yếu 2: Bão hòa JS (ln 2) làm mất task sau & phục hồi với λ=0.06",
                 fontsize=10.6, fontweight="bold", color="#1A202C", y=0.975)
    fig.text(0.5, 0.908,
             "Split MNIST (b=10, ảnh 28×28, 784 chiều, t*=100, π=128, TB 3 seeds) | W&B: 79w7rurp, cgzhb3uc, rnni4mx6",
             ha="center", va="center", fontsize=7.6, color="#4A5568")

    # Panel (a): Dual y-axis — Left: Accuracy (%), Right: Retained samples (max 2000)
    x = np.arange(len(methods))
    w = 0.35
    ax1_r = ax1.twinx()

    b1 = ax1.bar(x - w / 2, accs, yerr=stds, capsize=3.5, width=w,
                 color="#2B5B84", edgecolor="#2D3748", linewidth=0.85,
                 error_kw={"ecolor": "#1A202C", "elinewidth": 1.0}, label="Accuracy (%)", zorder=3)
    b2 = ax1_r.bar(x + w / 2, mems, width=w,
                   color="#C05621", edgecolor="#2D3748", linewidth=0.85,
                   label="Số mẫu nhớ", zorder=3)

    for idx, (bar, a, s) in enumerate(zip(b1, accs, stds)):
        x_txt = bar.get_x() + bar.get_width() * (0.36 if idx in (0, 2) else 0.5)
        ax1.text(x_txt, a + s + 1.8,
                 f"{a:.1f}%", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#1A365D", zorder=4)
    for idx, (bar, m_cnt) in enumerate(zip(b2, mems)):
        col = "#9B2C2C" if idx == 1 else "#7B341E"
        ax1_r.text(bar.get_x() + bar.get_width() / 2, m_cnt + 36,
                   f"{int(round(m_cnt)):,}".replace(",", "."), ha="center", va="bottom",
                   fontsize=8.0, fontweight="bold", color=col, zorder=4)

    ax1_r.annotate("Mất 92.9%\n(chỉ 142 mẫu)", xy=(1.18, 280), xytext=(1.04, 1280),
                   ha="center", va="center", fontsize=7.5, fontweight="bold", color="#9B2C2C",
                   arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.1),
                   bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FC8181", lw=0.85), zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.2)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.8, color="#1A365D", fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.spines["top"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8.2, colors="#1A365D")
    ax1.tick_params(axis="x", labelsize=8.2, colors="#2D3748")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="#A0AEC0", zorder=0)

    ax1_r.set_ylabel("Số mẫu (tối đa 2.000)", fontsize=8.5, color="#7B341E", fontweight="bold")
    ax1_r.set_ylim(0, 2280)
    ax1_r.set_yticks([0, 500, 1000, 1500, 2000])
    ax1_r.spines["top"].set_visible(False)
    ax1_r.tick_params(axis="y", labelsize=8.0, colors="#7B341E")

    ax1.set_title("(a) Accuracy & Số mẫu nhớ (TB 3 seeds)", fontsize=9.4, fontweight="bold", color="#1A202C", pad=5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white",
               edgecolor="#CBD5E0", fontsize=7.6)

    # Panel (b): Zero retention on digits 2-7 in JS Exact vs recovery in JS Dimwise (0.06)
    digits = np.arange(10)
    w2 = 0.36
    ax2.axvspan(1.5, 7.5, color="#FED7D7", alpha=0.38, zorder=1)
    ax2.bar(digits - w2 / 2, h_ex, width=w2, color="#C53030", edgecolor="#2D3748",
            linewidth=0.6, label="JS Exact (142 mẫu)", zorder=3)
    ax2.bar(digits + w2 / 2, h_dim06, width=w2, color="#2C7A7B", edgecolor="#2D3748",
            linewidth=0.6, label="JS Dim λ=0.06 (1.727 mẫu)", zorder=3)

    ax2.annotate("JS Exact: 0 mẫu\n(JS Dim: 115–351/lớp)", xy=(4.0, 14), xytext=(4.25, 255),
                 ha="center", va="center", fontsize=7.5, fontweight="bold", color="#9B2C2C",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec="#FC8181", lw=0.8), zorder=5)

    ax2.set_xticks(digits)
    ax2.set_xticklabels([str(d) for d in digits], fontsize=8.6)
    ax2.set_xlabel("Chữ số (0–9)", fontsize=8.8, color="#1A202C")
    ax2.set_ylabel("Số mẫu giữ lại", fontsize=8.8, color="#1A202C")
    ax2.set_ylim(0, 460)
    ax2.set_title("(b) Phục hồi các task sau (2–7)", fontsize=9.4, fontweight="bold", color="#1A202C", pad=5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.5)
    style_axes(ax2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.895], w_pad=2.3)
    out = Path("results/figures/weakness2_js_saturation.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {out.resolve()}")


def main():
    report = load_json("results/suite/full_report.json")
    plot_weakness_1(report)
    plot_weakness_2(report)


if __name__ == "__main__":
    main()
