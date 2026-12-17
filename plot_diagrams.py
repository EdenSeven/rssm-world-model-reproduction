"""
DreamerV3 (Nature 2025) 论文原理与架构示意图绘制脚本（图 1 ~ 图 4，300 DPI 高清 PNG）。

【小白导读：这 4 张图直观解释了 DreamerV3 的全部核心设计】
- 图 1 (`fig1_world_model_evolution.png`)：世界模型演进四大阶段时间线，突出 DreamerV3 (Nature 2025) 统一稳健范式；
- 图 2 (`fig2_dreamerv3_latent_compare.png`)：从 DreamerV1/V2 连续高斯潜状态升级为 DreamerV3 Unimix 离散分类 + 直通梯度；
- 图 3 (`fig3_dreamerv3_architecture.png`)：DreamerV3 完整双模块架构图（Symlog 编码、GRU+8x8 Unimix、Two-Hot 预测、百分位归一化 AC）；
- 图 4 (`fig4_symlog_twohot_mechanism.png`)：Symlog 压缩 + Two-Hot 线性插值分桶 + 5%–95% 百分位归一化的可视化原理图。
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC", "WenQuanYi Micro Hei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc="#EEF4FB", ec="#2B5C8F", lw=1.6, fontsize=9.5, bold=False, tc="#1A2530", subtext=None):
    """辅助函数：绘制圆角框并居中排版主副两行文字。"""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtext:
        ax.text(x + w / 2, y + h * 0.65, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtext, ha="center", va="center",
                fontsize=fontsize - 1.4, color="#4A5568", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#2D3748", lw=1.5, style="-|>", ls="-", rad=0.0, label=None, lx=0, ly=0, lsize=8.3):
    """辅助函数：绘制带可选文字标签的直/弧线箭头。"""
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=12,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                ha="center", va="center", fontsize=lsize, color=color,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)


def make_fig1_taxonomy():
    """图 1：世界模型技术演进时间线（突出 2025 年 Nature 正刊 DreamerV3）。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.plot([0.6, 9.9], [3.85, 3.85], color="#2B5C8F", lw=2.5, zorder=2)
    ax.annotate("", xy=(10.15, 3.85), xytext=(9.85, 3.85),
                arrowprops=dict(arrowstyle="-|>", color="#2B5C8F", lw=2.5))

    stages = [
        {
            "x": 0.35, "year": "2018–2021", "title": "第一阶段：早期连续 RSSM",
            "rep": "World Models / PlaNet / DreamerV1",
            "arch": "确定性 GRU + 高斯潜状态\nMSE 回归 + 需针对任务调参",
            "feat": "奠定潜空间做梦范式\n但对奖励尺度与噪声极敏感",
            "fc": "#EDF2F7", "ec": "#4A5568", "badge": "#4A5568"
        },
        {
            "x": 2.85, "year": "2023–2025 ★", "title": "第二阶段：尺度不变 DreamerV3",
            "rep": "DreamerV3 (Nature 2025 本文复现)",
            "arch": "Unimix 离散状态 + Two-Hot\nSymlog + 5%–95% 百分位归一化",
            "feat": "一套固定超参数通吃多域任务\n对奖励尺度与 POMDP 极鲁棒",
            "fc": "#EBF4FF", "ec": "#1E5AA8", "badge": "#1E5AA8"
        },
        {
            "x": 5.35, "year": "2024–2025", "title": "第三阶段：扩散与交互生成",
            "rep": "DIAMOND (NeurIPS 24) / Genie",
            "arch": "EDM 扩散逐帧去噪生成\n或时空视频 Transformer 自回归",
            "feat": "高保真视觉细节与物理规律\n但多步去噪采样算力开销大",
            "fc": "#FFF5EB", "ec": "#C05621", "badge": "#C05621"
        },
        {
            "x": 7.85, "year": "2024–2026", "title": "第四阶段：无解码器抽象规划",
            "rep": "TD-MPC2 / V-JEPA / DINO-WM",
            "arch": "舍弃像素重建，SimNorm + TwoHot\n在预训练视觉特征空间规划",
            "feat": "抗无关背景干扰、可扩至大参数\n代表具身智能世界模型前沿",
            "fc": "#EDFBF3", "ec": "#276749", "badge": "#276749"
        },
    ]

    for s in stages:
        cx = s["x"] + 1.1
        ax.scatter([cx], [3.85], s=110, color=s["badge"], edgecolor="white", linewidth=2, zorder=5)
        ax.text(cx, 4.18, s["year"], ha="center", va="center", fontsize=10, fontweight="bold", color=s["badge"])

        w, h, y = 2.25, 3.15, 0.3
        lw = 2.4 if "★" in s["year"] else 1.5
        card = FancyBboxPatch(
            (s["x"], y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=s["fc"], edgecolor=s["ec"], linewidth=lw, zorder=2
        )
        ax.add_patch(card)
        band = FancyBboxPatch(
            (s["x"], y + h - 0.55), w, 0.55,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=s["badge"], edgecolor=s["ec"], linewidth=1.0, zorder=3
        )
        ax.add_patch(band)
        ax.text(cx, y + h - 0.27, s["title"], ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white", zorder=4)
        ax.text(cx, y + h - 0.88, s["rep"], ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=s["ec"], zorder=4)
        ax.plot([s["x"] + 0.15, s["x"] + w - 0.15], [y + h - 1.15, y + h - 1.15],
                color=s["ec"], lw=0.7, alpha=0.4, zorder=3)
        ax.text(cx, y + h - 1.62, "核心机制：\n" + s["arch"], ha="center", va="center",
                fontsize=7.8, color="#1A202C", linespacing=1.35, zorder=4)
        ax.plot([s["x"] + 0.15, s["x"] + w - 0.15], [y + h - 2.12, y + h - 2.12],
                color=s["ec"], lw=0.7, alpha=0.4, zorder=3)
        ax.text(cx, y + 0.52, "特点与局限：\n" + s["feat"], ha="center", va="center",
                fontsize=7.8, color="#2D3748", linespacing=1.35, zorder=4)
        draw_arrow(ax, cx, 3.72, cx, y + h + 0.03, color=s["badge"], lw=1.4)

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig1_world_model_evolution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig2_latent_comparison():
    """图 2：DreamerV1/V2 连续高斯潜状态 vs DreamerV3 Unimix 离散分类潜状态结构对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=300)

    # Left: DreamerV1/V2 Continuous Gaussian RSSM
    ax = axes[0]
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.set_title("(a) 前代 DreamerV1/V2：连续高斯潜状态 RSSM", fontsize=9.8, fontweight="bold", color="#334155")

    draw_box(ax, 0.25, 1.45, 1.25, 0.72, "GRU 状态", subtext="$h_t$ (无归一化)", fc="#E2E8F0", ec="#475569", fontsize=8.6)
    draw_box(ax, 1.85, 2.25, 1.45, 0.72, "对角高斯分布", subtext="$\\mu_t, \\sigma_t \\in \\mathbb{R}^d$", fc="#FEF3C7", ec="#B45309", fontsize=8.5)
    draw_box(ax, 1.85, 0.55, 1.45, 0.72, "重参数化采样", subtext="$z_t = \\mu_t + \\sigma_t \\odot \\epsilon$", fc="#FCE7F3", ec="#BE185D", fontsize=8.4)
    draw_box(ax, 3.65, 1.45, 1.3, 0.72, "标量 MSE 预测", subtext="受奖励尺度剧烈影响", fc="#FEE2E2", ec="#DC2626", fontsize=8.4)
    draw_arrow(ax, 1.52, 1.95, 1.83, 2.55, color="#475569")
    draw_arrow(ax, 2.57, 2.23, 2.57, 1.29, color="#BE185D")
    draw_arrow(ax, 3.32, 0.92, 3.63, 1.65, color="#DC2626")
    draw_arrow(ax, 1.52, 1.75, 3.63, 1.75, color="#475569", ls="--")
    ax.text(2.6, 0.16, "缺陷：高斯方差易坍塌；单模态难以表达跳变；MSE 梯度随奖励尺度爆炸",
            ha="center", va="center", fontsize=7.8, color="#991B1B")

    # Right: DreamerV3 Unimix Discrete Categorical + Straight-Through
    ax = axes[1]
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.set_title("(b) DreamerV3 (Nature 2025)：Unimix 离散分类 + 直通梯度", fontsize=9.8, fontweight="bold", color="#1E3A8A")

    draw_box(ax, 0.25, 1.45, 1.25, 0.72, "RMSNorm+GRU", subtext="$h_t$ (激活稳健)", fc="#DBEAFE", ec="#1D4ED8", bold=True, fontsize=8.6)
    draw_box(ax, 1.82, 2.25, 1.55, 0.72, "8×8 Unimix 分类", subtext="$(1-\\epsilon)\\mathrm{softmax}+\\frac{\\epsilon}{8}$", fc="#DCFCE7", ec="#15803D", bold=True, fontsize=8.3)
    draw_box(ax, 1.82, 0.55, 1.55, 0.72, "直通梯度 One-Hot", subtext="$z_t = \\mathrm{oh} + p - \\mathrm{sg}(p)$", fc="#EDE9FE", ec="#6D28D9", bold=True, fontsize=8.3)
    draw_box(ax, 3.68, 1.45, 1.32, 0.72, "Two-Hot 分布头", subtext="交叉熵 · 尺度不变", fc="#E0F2FE", ec="#0369A1", bold=True, fontsize=8.4)
    draw_arrow(ax, 1.52, 1.95, 1.80, 2.55, color="#1D4ED8")
    draw_arrow(ax, 2.59, 2.23, 2.59, 1.29, color="#6D28D9")
    draw_arrow(ax, 3.39, 0.92, 3.66, 1.65, color="#0369A1")
    draw_arrow(ax, 1.52, 1.75, 3.66, 1.75, color="#1D4ED8", ls="--")
    ax.text(2.6, 0.16, "优势：多组稀疏编码表达力强；1% 混合防零概率；Free Bits + 非对称 KL",
            ha="center", va="center", fontsize=7.8, color="#1E40AF")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_dreamerv3_latent_compare.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3_dreamerv3_architecture():
    """图 3：DreamerV3 (Nature 2025) 完整双模块架构图。"""
    fig, ax = plt.subplots(figsize=(10.6, 4.9), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    # Left panel: World Model Learning
    bg1 = FancyBboxPatch((0.15, 0.2), 6.0, 4.5, boxstyle="round,pad=0.04,rounding_size=0.1",
                         fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="--", zorder=1)
    ax.add_patch(bg1)
    ax.text(3.15, 4.48, "模块一：DreamerV3 离散 RSSM 世界模型学习（闭环滤波）",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A")

    draw_box(ax, 0.35, 2.85, 1.15, 0.65, "上一步潜状态", subtext="$(h_{t-1}, z_{t-1})$", fc="#EDF2F7", ec="#4A5568", fontsize=8.6)
    draw_box(ax, 0.35, 1.80, 1.15, 0.60, "历史动作", subtext="$a_{t-1}$", fc="#FFF5EB", ec="#C05621", fontsize=8.6)
    draw_box(ax, 0.35, 0.55, 1.15, 0.70, "Symlog 编码", subtext="$\\mathrm{symlog}(o_t)$", fc="#DCFCE7", ec="#15803D", fontsize=8.5)

    draw_box(ax, 1.92, 2.28, 1.38, 0.88, "GRU 循环记忆", subtext="RMSNorm+SiLU", fc="#DBEAFE", ec="#1D4ED8", bold=True, fontsize=8.5)
    draw_box(ax, 1.92, 0.55, 1.38, 0.70, "特征编码器", subtext="$e_t=\\mathrm{Enc}(\\mathrm{sym}(o_t))$", fc="#DCFCE7", ec="#15803D", fontsize=8.3)

    draw_box(ax, 3.72, 3.30, 2.15, 0.72, "动力学先验（1% Unimix）", subtext="$p_\\theta(z_t \\mid h_t)$ (8×8 离散)", fc="#FEF3C7", ec="#B45309", bold=True, fontsize=8.4)
    draw_box(ax, 3.72, 1.50, 2.15, 0.72, "表征后验（直通梯度）", subtext="$q_\\theta(z_t \\mid h_t, e_t)$", fc="#FCE7F3", ec="#BE185D", bold=True, fontsize=8.4)
    draw_box(ax, 3.74, 2.52, 2.11, 0.46, "Free Bits(1.0) + 非对称 KL (1.0:0.1)", fc="#FFF1F2", ec="#E11D48", lw=1.2, fontsize=7.6, tc="#9F1239")
    draw_box(ax, 3.72, 0.38, 2.22, 0.76, "Symlog 解码 & Two-Hot 奖励", subtext="$\\hat{o}_t^{\\mathrm{sym}},\\; \\mathcal{L}_{\\mathrm{TwoHot}}(l_t^r, r_t)$", fc="#EDE9FE", ec="#6D28D9", fontsize=8.0)

    draw_arrow(ax, 1.52, 3.10, 1.90, 2.84, color="#1D4ED8")
    draw_arrow(ax, 1.52, 2.10, 1.90, 2.56, color="#C05621")
    draw_arrow(ax, 1.52, 0.90, 1.90, 0.90, color="#15803D")
    draw_arrow(ax, 3.32, 2.90, 3.70, 3.58, color="#B45309", label="$h_t$", lx=-0.10, ly=0.14)
    draw_arrow(ax, 3.32, 2.48, 3.70, 1.95, color="#BE185D")
    draw_arrow(ax, 3.32, 0.95, 3.70, 1.72, color="#15803D", label="$e_t$", lx=0.04, ly=-0.15)
    draw_arrow(ax, 4.79, 3.28, 4.79, 3.00, color="#E11D48")
    draw_arrow(ax, 4.79, 2.24, 4.79, 2.50, color="#E11D48")
    draw_arrow(ax, 4.79, 1.48, 4.79, 1.16, color="#6D28D9", label="$[h_t, z_t]$", lx=0.45, ly=0.0)

    # Right panel: Scale-invariant Imagination AC
    bg2 = FancyBboxPatch((6.38, 0.2), 4.07, 4.5, boxstyle="round,pad=0.04,rounding_size=0.1",
                         fc="#FFFBEB", ec="#D97706", lw=1.2, ls="--", zorder=1)
    ax.add_patch(bg2)
    ax.text(8.41, 4.48, "模块二：尺度不变潜空间想象 Actor-Critic",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#92400E")

    draw_box(ax, 6.65, 3.30, 3.52, 0.72, "初始后验潜状态（停止梯度）", subtext="$s_\\tau = [h_\\tau, z_\\tau]$", fc="#FCE7F3", ec="#BE185D", fontsize=8.5)
    draw_box(ax, 6.65, 2.20, 1.62, 0.72, "Actor 策略", subtext="$\\hat{a}_\\tau \\sim \\pi_\\psi(s_\\tau)$", fc="#DBEAFE", ec="#1D4ED8", bold=True, fontsize=8.3)
    draw_box(ax, 8.55, 2.20, 1.62, 0.72, "冻结先验转移", subtext="STE 离散滚动 $H$ 步", fc="#FEF3C7", ec="#B45309", bold=True, fontsize=8.1)
    draw_box(ax, 6.65, 1.18, 3.52, 0.68, "5%–95% 百分位归一化与 $\\lambda$-回报", subtext="$S=\\max(1,\\mathrm{Per}_{95}-\\mathrm{Per}_5),\\; V_\\lambda / S$", fc="#EDE9FE", ec="#6D28D9", fontsize=8.1)
    draw_box(ax, 6.65, 0.36, 1.64, 0.56, "Actor 更新", subtext="$\\max_\\psi (V_\\lambda/S + \\eta\\mathcal{H})$", fc="#DCFCE7", ec="#15803D", fontsize=7.9)
    draw_box(ax, 8.53, 0.36, 1.64, 0.56, "Two-Hot Critic", subtext="$\\mathcal{L}_{\\mathrm{TwoHot}}(l_\\phi^v, V_\\lambda)$", fc="#FEE2E2", ec="#B91C1C", fontsize=7.9)

    draw_arrow(ax, 5.89, 1.88, 6.63, 3.60, color="#BE185D", lw=1.6, ls="--", rad=-0.12, label="梦境起点", lx=-0.04, ly=0.18)
    draw_arrow(ax, 7.46, 3.28, 7.46, 2.94, color="#1D4ED8")
    draw_arrow(ax, 8.29, 2.56, 8.53, 2.56, color="#C05621", label="$\\hat{a}_\\tau$", ly=0.18)
    draw_arrow(ax, 9.36, 2.94, 8.92, 3.28, color="#B45309", rad=0.25, label="循环 $H$ 步", lx=0.52, ly=0.05)
    draw_arrow(ax, 8.41, 2.18, 8.41, 1.88, color="#6D28D9")
    draw_arrow(ax, 7.47, 1.16, 7.47, 0.94, color="#15803D")
    draw_arrow(ax, 9.35, 1.16, 9.35, 0.94, color="#B91C1C")

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig3_dreamerv3_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig4_symlog_twohot_mechanism():
    """图 4：Symlog 压缩曲线、Two-Hot 线性分桶编码与 5%–95% 百分位尺度不变性示意图。"""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), dpi=300)

    # (a) Symlog compression curve
    ax = axes[0]
    xs = np.linspace(-1000, 1000, 500)
    ys = np.sign(xs) * np.log1p(np.abs(xs))
    ax.plot(xs, ys, color="#1E5AA8", lw=2.3, label="$\\mathrm{symlog}(x)$")
    ax.axhline(0, color="#CBD5E1", lw=0.8)
    ax.axvline(0, color="#CBD5E1", lw=0.8)
    ax.scatter([-1000, 0, 1000], [-np.log1p(1000), 0, np.log1p(1000)], color="#DC2626", zorder=5, s=30)
    ax.annotate("$-1000 \\to -6.91$", xy=(-1000, -6.91), xytext=(-780, -4.5),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8, color="#DC2626")
    ax.annotate("$+1000 \\to +6.91$", xy=(1000, 6.91), xytext=(220, 4.3),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8, color="#DC2626")
    ax.set_title("(a) Symlog 对称对数压缩", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("原始奖励/观测值 $x$", fontsize=8.5)
    ax.set_ylabel("压缩值 $\\mathrm{symlog}(x)$", fontsize=8.5)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Two-Hot bin interpolation illustration
    ax = axes[1]
    bins = np.arange(-10, -3, 1.0)
    weights = np.zeros_like(bins)
    # Example target symlog(y) = -7.35 -> 0.35 on -8, 0.65 on -7
    weights[2] = 0.35
    weights[3] = 0.65
    colors = ["#CBD5E1" if w == 0 else "#1E5AA8" for w in weights]
    ax.bar(bins, weights, width=0.62, color=colors, edgecolor="#334155", lw=1.0)
    ax.axvline(-7.35, color="#DC2626", ls="--", lw=1.8, label="目标 $\\mathrm{symlog}(y)=-7.35$")
    ax.text(-8.0, 0.40, "0.35", ha="center", fontsize=8.2, fontweight="bold", color="#1E5AA8")
    ax.text(-7.0, 0.70, "0.65", ha="center", fontsize=8.2, fontweight="bold", color="#1E5AA8")
    ax.set_ylim(0, 0.92)
    ax.set_title("(b) Two-Hot 相邻桶线性插值编码", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Symlog 离散桶中心 $b_k$", fontsize=8.5)
    ax.set_ylabel("Two-Hot 目标权重", fontsize=8.5)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) 5%-95% Percentile Normalization vs Outliers
    ax = axes[2]
    rng = np.random.default_rng(7)
    vals = np.concatenate([rng.normal(-120, 35, 95), np.array([-1500, -1400, -1350, 50, 80])])
    ax.hist(vals, bins=28, color="#93C5FD", edgecolor="#1E5AA8", alpha=0.85)
    p5, p95 = np.percentile(vals, [5, 95])
    ax.axvline(p5, color="#059669", lw=2.0, ls="--", label=f"5% 分位 ({p5:.0f})")
    ax.axvline(p95, color="#D97706", lw=2.0, ls="--", label=f"95% 分位 ({p95:.0f})")
    ax.axvspan(p5, p95, color="#DCFCE7", alpha=0.35, label="尺度 $S=\\max(1, P_{95}-P_5)$")
    ax.set_title("(c) 5%–95% 百分位抗离群缩放", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("想象轨迹回报 $V_\\lambda$", fontsize=8.5)
    ax.set_ylabel("样本频数", fontsize=8.5)
    ax.legend(fontsize=7.4, loc="upper left", frameon=True)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_symlog_twohot_mechanism.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_taxonomy()
    make_fig2_latent_comparison()
    make_fig3_dreamerv3_architecture()
    make_fig4_symlog_twohot_mechanism()
    print("Generated DreamerV3 Figures 1-4 successfully in", OUT_DIR)
