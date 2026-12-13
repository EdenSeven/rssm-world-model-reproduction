"""
论文原理与架构示意图绘制脚本（自动生成 图 1 ~ 图 4，300 DPI 高清 PNG）。

【小白导读：这 4 张原理图是理解世界模型的最佳路线图！】
本脚本用 Matplotlib 矢量绘图原生绘制论文前几章的 4 张概念/架构图，输出到 `figures/` 目录：
- 图 1 (`fig1_world_model_evolution.png`)：世界模型四大演进范式时间线（V-M-C -> RSSM -> Transformer/Diffusion -> JEPA）；
- 图 2 (`fig2_pgm_comparison.png`)：概率图模型对比（纯确定 Det-RNN vs 纯随机 Stoch-SSM vs 完整 RSSM）；
- 图 3 (`fig3_rssm_architecture.png`)：Dreamer-RSSM 完整双模块架构图（左：闭环滤波学世界模型；右：潜空间做梦学策略）；
- 图 4 (`fig4_imagination_rollout.png`)：潜空间 H 步开环想象与解析梯度反传示意图（红色虚线展示梯度如何穿过冻结的世界模型）。
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np

# Configure crisp cross-platform Chinese + English academic typography
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC", "WenQuanYi Micro Hei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc="#EEF4FB", ec="#2B5C8F", lw=1.6, fontsize=9.5, bold=False, tc="#1A2530", subtext=None):
    """辅助绘图函数：在坐标 (x, y) 绘制带圆角阴影风格的流程图方框，支持主标题 + 副标题两行文字。"""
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
                fontsize=fontsize - 1.5, color="#4A5568", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#2D3748", lw=1.5, style="-|>", ls="-", rad=0.0, label=None, lx=0, ly=0, lsize=8.5):
    """辅助绘图函数：绘制从 (x1, y1) 到 (x2, y2) 的直线或弧线箭头（rad 控制弯曲度），可选带白底标签。"""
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
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)


def make_fig1_taxonomy():
    """图 1：世界模型技术演进四大范式时间线（从 2018 经典 V-M-C 到如今的 V-JEPA / DINO-WM）。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Timeline bar
    ax.plot([0.6, 9.9], [3.85, 3.85], color="#2B5C8F", lw=2.5, zorder=2)
    ax.annotate("", xy=(10.15, 3.85), xytext=(9.85, 3.85),
                arrowprops=dict(arrowstyle="-|>", color="#2B5C8F", lw=2.5))

    stages = [
        {
            "x": 0.35, "year": "2018", "title": "第一阶段：经典 V-M-C 范式",
            "rep": "World Models (Ha & Schmidhuber)",
            "arch": "VAE 压缩 + MDN-RNN 预测\n+ CMA-ES 梦境进化控制",
            "feat": "首次实现完全在梦境中训练策略\n结构直观，但分阶段训练易脱节",
            "fc": "#EDF2F7", "ec": "#4A5568", "badge": "#4A5568"
        },
        {
            "x": 2.85, "year": "2019–2023", "title": "第二阶段：潜在动力学 RSSM ★",
            "rep": "PlaNet / DreamerV1–V3 (本文复现)",
            "arch": "确定性 GRU + 随机潜状态 z\nKL平衡 + 潜空间梯度反传 AC",
            "feat": "样本效率极高，端到端协同优化\n强化学习与控制领域的黄金基准",
            "fc": "#EBF4FF", "ec": "#1E5AA8", "badge": "#1E5AA8"
        },
        {
            "x": 5.35, "year": "2022–2024", "title": "第三阶段：序列/扩散生成派",
            "rep": "IRIS / DIAMOND / Genie",
            "arch": "离散 Token 自回归 Transformer\n或条件扩散模型逐帧去噪生成",
            "feat": "高保真视觉细节与长程记忆\n但采样延迟与训练算力开销高",
            "fc": "#FFF5EB", "ec": "#C05621", "badge": "#C05621"
        },
        {
            "x": 7.85, "year": "2024–至今", "title": "第四阶段：抽象表征与物理预测",
            "rep": "V-JEPA / DINO-WM / TD-MPC2",
            "arch": "舍弃像素重建解码器\n在高层抽象特征空间预测未来",
            "feat": "免受无关背景像素干扰\n轻量化规划，契合具身智能前沿",
            "fc": "#EDFBF3", "ec": "#276749", "badge": "#276749"
        },
    ]

    for s in stages:
        cx = s["x"] + 1.1
        # Timeline node
        ax.scatter([cx], [3.85], s=110, color=s["badge"], edgecolor="white", linewidth=2, zorder=5)
        ax.text(cx, 4.18, s["year"], ha="center", va="center", fontsize=10, fontweight="bold", color=s["badge"])

        # Card
        w = 2.25
        h = 3.15
        y = 0.3
        lw = 2.4 if "★" in s["title"] else 1.5
        card = FancyBboxPatch(
            (s["x"], y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=s["fc"], edgecolor=s["ec"], linewidth=lw, zorder=2
        )
        ax.add_patch(card)
        # Header band
        band = FancyBboxPatch(
            (s["x"], y + h - 0.55), w, 0.55,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=s["badge"], edgecolor=s["ec"], linewidth=1.0, zorder=3
        )
        ax.add_patch(band)
        ax.text(cx, y + h - 0.27, s["title"], ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="white", zorder=4)

        ax.text(cx, y + h - 0.88, s["rep"], ha="center", va="center",
                fontsize=8.1, fontweight="bold", color=s["ec"], zorder=4)
        ax.plot([s["x"] + 0.15, s["x"] + w - 0.15], [y + h - 1.15, y + h - 1.15],
                color=s["ec"], lw=0.7, alpha=0.4, zorder=3)
        ax.text(cx, y + h - 1.62, "核心机制：\n" + s["arch"], ha="center", va="center",
                fontsize=7.9, color="#1A202C", linespacing=1.35, zorder=4)
        ax.plot([s["x"] + 0.15, s["x"] + w - 0.15], [y + h - 2.12, y + h - 2.12],
                color=s["ec"], lw=0.7, alpha=0.4, zorder=3)
        ax.text(cx, y + 0.52, "特点与权衡：\n" + s["feat"], ha="center", va="center",
                fontsize=7.8, color="#2D3748", linespacing=1.35, zorder=4)

        draw_arrow(ax, cx, 3.72, cx, y + h + 0.03, color=s["badge"], lw=1.4)

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig1_world_model_evolution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig2_pgm_comparison():
    """图 2：三种状态空间模型的概率图结构对比（方块代表确定性记忆 h_t，圆圈代表随机隐变量 z_t）。"""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), dpi=300)
    titles = [
        "(a) 纯确定性递归模型 (Det-RNN)",
        "(b) 纯随机状态空间模型 (Stoch-SSM)",
        "(c) 循环状态空间模型 (RSSM，本文复现)",
    ]

    for idx, ax in enumerate(axes):
        ax.set_xlim(0, 4.2)
        ax.set_ylim(0, 3.5)
        ax.axis("off")
        ax.set_title(titles[idx], fontsize=9.8, fontweight="bold", color="#1A2530", pad=6)

        xs = [0.85, 2.1, 3.35]
        for t_i, x in enumerate(xs):
            t_lbl = ["t-1", "t", "t+1"][t_i]
            # Action node at bottom
            if t_i < 2:
                ax.text(x + 0.62, 0.38, f"$a_{{{t_lbl}}}$", ha="center", va="center",
                        fontsize=9, bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5EB", ec="#C05621", lw=1.2))
            # Obs node at top
            obs_c = Circle((x, 3.0), 0.27, fc="#EDF2F7", ec="#4A5568", lw=1.4, zorder=3)
            ax.add_patch(obs_c)
            ax.text(x, 3.0, f"$o_{{{t_lbl}}}$", ha="center", va="center", fontsize=9, zorder=4)

            if idx == 0:
                # Det-RNN: only square deterministic nodes h_t
                box = FancyBboxPatch((x - 0.27, 1.45), 0.54, 0.54,
                                     boxstyle="square,pad=0.0", fc="#DBEAFE", ec="#1D4ED8", lw=1.6, zorder=3)
                ax.add_patch(box)
                ax.text(x, 1.72, f"$h_{{{t_lbl}}}$", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
                draw_arrow(ax, x, 2.02, x, 2.71, color="#2D3748", lw=1.3)
                if t_i < 2:
                    draw_arrow(ax, x + 0.30, 1.72, xs[t_i + 1] - 0.30, 1.72, color="#1D4ED8", lw=1.8)
                    draw_arrow(ax, x + 0.62, 0.62, xs[t_i + 1] - 0.12, 1.43, color="#C05621", lw=1.2)
            elif idx == 1:
                # Stoch-SSM: only circular stochastic nodes z_t
                c = Circle((x, 1.72), 0.29, fc="#FCE7F3", ec="#BE185D", lw=1.6, zorder=3)
                ax.add_patch(c)
                ax.text(x, 1.72, f"$z_{{{t_lbl}}}$", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
                draw_arrow(ax, x, 2.04, x, 2.71, color="#2D3748", lw=1.3)
                if t_i < 2:
                    draw_arrow(ax, x + 0.32, 1.72, xs[t_i + 1] - 0.32, 1.72, color="#BE185D", lw=1.6, ls="--")
                    draw_arrow(ax, x + 0.62, 0.62, xs[t_i + 1] - 0.12, 1.42, color="#C05621", lw=1.2)
            else:
                # RSSM: square h_t (y=1.15) + circle z_t (y=2.05)
                box = FancyBboxPatch((x - 0.24, 0.96), 0.48, 0.44,
                                     boxstyle="square,pad=0.0", fc="#DBEAFE", ec="#1D4ED8", lw=1.6, zorder=3)
                ax.add_patch(box)
                ax.text(x, 1.18, f"$h_{{{t_lbl}}}$", ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)

                c = Circle((x, 2.08), 0.25, fc="#FCE7F3", ec="#BE185D", lw=1.6, zorder=3)
                ax.add_patch(c)
                ax.text(x, 2.08, f"$z_{{{t_lbl}}}$", ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)

                # h -> z (prior), z -> o, h -> o (curved)
                draw_arrow(ax, x, 1.43, x, 1.81, color="#BE185D", lw=1.3, ls="--")
                draw_arrow(ax, x, 2.35, x, 2.71, color="#2D3748", lw=1.3)
                draw_arrow(ax, x - 0.22, 1.38, x - 0.22, 2.75, color="#1D4ED8", lw=1.0, rad=-0.22)
                if t_i < 2:
                    # h_{t-1} -> h_t (deterministic path)
                    draw_arrow(ax, x + 0.26, 1.18, xs[t_i + 1] - 0.26, 1.18, color="#1D4ED8", lw=1.8)
                    # z_{t-1} -> h_t
                    draw_arrow(ax, x + 0.22, 1.94, xs[t_i + 1] - 0.22, 1.35, color="#7C3AED", lw=1.3)
                    # a_{t-1} -> h_t
                    draw_arrow(ax, x + 0.62, 0.58, xs[t_i + 1] - 0.08, 0.94, color="#C05621", lw=1.2)

    # Legend strip at bottom
    handles = [
        mpatches.Patch(fc="#DBEAFE", ec="#1D4ED8", label="确定性循环状态 $h_t$（长程记忆）"),
        mpatches.Patch(fc="#FCE7F3", ec="#BE185D", label="随机潜在状态 $z_t$（不确定性建模）"),
        mpatches.Patch(fc="#EDF2F7", ec="#4A5568", label="环境观测 $o_t$"),
        mpatches.Patch(fc="#FFF5EB", ec="#C05621", label="控制动作 $a_t$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, "fig2_pgm_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3_rssm_architecture():
    """图 3：Dreamer-RSSM 完整双模块架构（左半：闭环滤波与 KL 平衡；右半：冻结先验做梦与 Actor-Critic 优化）。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    # Left panel: World Model Learning (Closed-loop Posterior Filtering)
    bg1 = FancyBboxPatch((0.15, 0.2), 5.95, 4.4, boxstyle="round,pad=0.04,rounding_size=0.1",
                         fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="--", zorder=1)
    ax.add_patch(bg1)
    ax.text(3.12, 4.4, "模块一：RSSM 世界模型表示与动力学学习（闭环滤波）",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")

    # Inputs
    draw_box(ax, 0.35, 2.8, 1.15, 0.65, "上一步状态", subtext="$(h_{t-1}, z_{t-1})$", fc="#EDF2F7", ec="#4A5568", fontsize=8.8)
    draw_box(ax, 0.35, 1.75, 1.15, 0.6, "历史动作", subtext="$a_{t-1}$", fc="#FFF5EB", ec="#C05621", fontsize=8.8)
    draw_box(ax, 0.35, 0.55, 1.15, 0.65, "真实观测", subtext="$o_t$", fc="#EDFBF3", ec="#276749", fontsize=8.8)

    # GRU & Encoder
    draw_box(ax, 1.95, 2.25, 1.35, 0.9, "确定性递归单元", subtext="GRU: $h_t = f_\\theta(\\cdot)$", fc="#DBEAFE", ec="#1D4ED8", bold=True, fontsize=8.8)
    draw_box(ax, 1.95, 0.55, 1.35, 0.65, "观测编码器", subtext="MLP: $e_t = \\mathrm{Enc}(o_t)$", fc="#DCFCE7", ec="#15803D", fontsize=8.6)

    # Prior & Posterior
    draw_box(ax, 3.75, 3.25, 1.95, 0.72, "转移先验网络", subtext="$p_\\theta(z_t \\mid h_t)$", fc="#FEF3C7", ec="#B45309", bold=True, fontsize=8.8)
    draw_box(ax, 3.75, 1.45, 1.95, 0.72, "表示后验网络", subtext="$q_\\theta(z_t \\mid h_t, e_t)$", fc="#FCE7F3", ec="#BE185D", bold=True, fontsize=8.8)

    # KL Balancing badge
    draw_box(ax, 3.78, 2.48, 1.89, 0.44, "KL平衡 ($\\alpha=0.8$) + Free Nats", fc="#FFF1F2", ec="#E11D48", lw=1.2, fontsize=7.9, tc="#9F1239")

    # Decoder & Reward Head
    draw_box(ax, 3.75, 0.38, 2.1, 0.72, "解码与奖励预测头", subtext="$\\hat{o}_t = \\mathrm{Dec}(h_t,z_t),\\; \\hat{r}_t = \\mathrm{Rew}(h_t,z_t)$", fc="#EDE9FE", ec="#6D28D9", fontsize=8.1)

    # Arrows inside Left panel
    draw_arrow(ax, 1.52, 3.05, 1.93, 2.82, color="#1D4ED8")
    draw_arrow(ax, 1.52, 2.05, 1.93, 2.52, color="#C05621")
    draw_arrow(ax, 1.52, 0.87, 1.93, 0.87, color="#15803D")
    draw_arrow(ax, 3.32, 2.88, 3.73, 3.55, color="#B45309", label="$h_t$", lx=-0.12, ly=0.14)
    draw_arrow(ax, 3.32, 2.45, 3.73, 1.92, color="#BE185D")
    draw_arrow(ax, 3.32, 0.95, 3.73, 1.68, color="#15803D", label="$e_t$", lx=0.05, ly=-0.15)
    draw_arrow(ax, 4.72, 3.23, 4.72, 2.94, color="#E11D48", style="-|>")
    draw_arrow(ax, 4.72, 2.19, 4.72, 2.46, color="#E11D48", style="-|>")
    draw_arrow(ax, 4.72, 1.43, 4.72, 1.12, color="#6D28D9", label="$[h_t, z_t]$", lx=0.42, ly=0.0)

    # Right panel: Latent Imagination Actor-Critic
    bg2 = FancyBboxPatch((6.35, 0.2), 4.0, 4.4, boxstyle="round,pad=0.04,rounding_size=0.1",
                         fc="#FFFBEB", ec="#D97706", lw=1.2, ls="--", zorder=1)
    ax.add_patch(bg2)
    ax.text(8.35, 4.4, "模块二：潜在空间想象与策略优化",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#92400E")

    draw_box(ax, 6.65, 3.25, 3.4, 0.72, "初始后验潜状态（停止梯度）", subtext="$s_\\tau = [h_\\tau, z_\\tau],\\; \\tau=t$", fc="#FCE7F3", ec="#BE185D", fontsize=8.6)
    draw_box(ax, 6.65, 2.15, 1.55, 0.72, "Actor 策略网络", subtext="$\\hat{a}_\\tau \\sim \\pi_\\psi(s_\\tau)$", fc="#DBEAFE", ec="#1D4ED8", bold=True, fontsize=8.4)
    draw_box(ax, 8.5, 2.15, 1.55, 0.72, "冻结 RSSM 先验", subtext="$p_\\theta(\\hat{s}_{\\tau+1} \\mid \\hat{s}_\\tau, \\hat{a}_\\tau)$", fc="#FEF3C7", ec="#B45309", bold=True, fontsize=8.2)
    draw_box(ax, 6.65, 1.15, 3.4, 0.65, "想象轨迹 $H$ 步展开与 $\\lambda$-回报估计", subtext="$V_\\lambda(\\hat{s}_\\tau) = \\hat{r}_\\tau + \\gamma[(1-\\lambda)v_{\\bar{\\phi}} + \\lambda V_\\lambda(\\hat{s}_{\\tau+1})]$", fc="#EDE9FE", ec="#6D28D9", fontsize=8.2)
    draw_box(ax, 6.65, 0.35, 1.58, 0.55, "Actor 梯度更新", subtext="$\\max_\\psi \\mathbb{E}[V_\\lambda + \\eta\\mathcal{H}]$", fc="#DCFCE7", ec="#15803D", fontsize=8.0)
    draw_box(ax, 8.47, 0.35, 1.58, 0.55, "Critic 回归更新", subtext="$\\min_\\phi (v_\\phi - \\mathrm{sg}(V_\\lambda))^2$", fc="#FEE2E2", ec="#B91C1C", fontsize=8.0)

    # Cross-panel transfer arrow
    draw_arrow(ax, 5.72, 1.85, 6.63, 3.55, color="#BE185D", lw=1.6, ls="--", rad=-0.12, label="采样起点", lx=-0.05, ly=0.18)

    # Arrows inside Right panel
    draw_arrow(ax, 7.42, 3.23, 7.42, 2.89, color="#1D4ED8")
    draw_arrow(ax, 8.22, 2.51, 8.48, 2.51, color="#C05621", label="$\\hat{a}_\\tau$", ly=0.18)
    draw_arrow(ax, 9.27, 2.89, 8.85, 3.23, color="#B45309", rad=0.25, label="循环 $H$ 步", lx=0.52, ly=0.05)
    draw_arrow(ax, 8.35, 2.13, 8.35, 1.82, color="#6D28D9")
    draw_arrow(ax, 7.44, 1.13, 7.44, 0.92, color="#15803D")
    draw_arrow(ax, 9.26, 1.13, 9.26, 0.92, color="#B91C1C")

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig3_rssm_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig4_imagination_rollout():
    """图 4：潜空间 H 步开环想象展开图（绿色为真实滤波热身，蓝色为纯脑内推演，红虚线为重参数化梯度回传路径）。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.1), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Background zones
    z1 = FancyBboxPatch((0.2, 0.25), 2.55, 3.7, boxstyle="round,pad=0.04,rounding_size=0.1",
                        fc="#F0FDF4", ec="#16A34A", lw=1.2, ls="--", zorder=1)
    z2 = FancyBboxPatch((2.95, 0.25), 7.35, 3.7, boxstyle="round,pad=0.04,rounding_size=0.1",
                        fc="#EFF6FF", ec="#2563EB", lw=1.2, ls="--", zorder=1)
    ax.add_patch(z1)
    ax.add_patch(z2)
    ax.text(1.47, 3.72, "真实轨迹上下文滤波", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#166534")
    ax.text(6.62, 3.72, "纯潜在空间 $H$ 步开环想象与解析梯度回传（无需真实环境交互）",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E40AF")

    xs = [0.85, 2.15, 3.75, 5.45, 7.15, 9.25]
    labels = ["t-1", "t", "t+1", "t+2", "...", "t+H"]

    for i, (x, lb) in enumerate(zip(xs, labels)):
        if lb == "...":
            ax.text(x, 1.72, "···", ha="center", va="center", fontsize=22, fontweight="bold", color="#3B82F6")
            continue
        is_real = i < 2
        fc = "#DCFCE7" if is_real else "#DBEAFE"
        ec = "#15803D" if is_real else "#1D4ED8"
        state_lbl = f"$s_{{{lb}}}$" if is_real else f"$\\hat{{s}}_{{{lb}}}$"
        draw_box(ax, x - 0.42, 1.42, 0.84, 0.6, state_lbl, fc=fc, ec=ec, bold=True, fontsize=10)

        if is_real:
            draw_box(ax, x - 0.35, 2.38, 0.7, 0.44, f"$o_{{{lb}}}$", fc="white", ec="#15803D", fontsize=8.8)
            draw_arrow(ax, x, 2.36, x, 2.04, color="#15803D", lw=1.3)
        else:
            # Predicted reward and value
            draw_box(ax, x - 0.50, 2.34, 1.00, 0.48, f"$\\hat{{r}}_{{{lb}}},\\; v_\\phi$", fc="#EDE9FE", ec="#6D28D9", fontsize=8.4)
            draw_arrow(ax, x, 2.04, x, 2.32, color="#6D28D9", lw=1.3)

        # Action below for imagined transitions
        if 1 <= i < len(xs) - 1 and lb != "...":
            a_lbl = f"$\\hat{{a}}_{{{lb}}}$"
            draw_box(ax, x - 0.35, 0.52, 0.7, 0.44, a_lbl, fc="#FFF5EB", ec="#C05621", fontsize=8.8)
            draw_arrow(ax, x, 1.40, x, 0.98, color="#1D4ED8", lw=1.2)
            nxt_x = xs[i + 1]
            if labels[i + 1] != "...":
                draw_arrow(ax, x + 0.37, 0.74, nxt_x - 0.38, 1.42, color="#C05621", lw=1.3)

        # State transition forward arrows
        if i < len(xs) - 1:
            nxt_x = xs[i + 1]
            if labels[i + 1] == "...":
                draw_arrow(ax, x + 0.44, 1.72, nxt_x - 0.35, 1.72, color="#2563EB", lw=1.6)
            else:
                draw_arrow(ax, x + 0.44, 1.72, nxt_x - 0.44, 1.72,
                           color="#15803D" if i == 0 else "#2563EB", lw=1.6)

    # Connect "..." to t+H
    draw_arrow(ax, 7.52, 1.72, 8.81, 1.72, color="#2563EB", lw=1.6)

    # Red dashed gradient backprop arc cleanly between rewards (y=2.82) and title (y=3.72)
    draw_arrow(ax, 9.25, 2.86, 3.75, 2.86, color="#DC2626", lw=1.8, ls="--", rad=0.14,
               label="解析梯度反传 $\\nabla_\\psi V_\\lambda$（经重参数化穿过冻结 RSSM 动力学）", ly=0.34, lsize=8.3)
    draw_arrow(ax, 3.75, 1.39, 2.52, 0.82, color="#DC2626", lw=1.6, ls="--", rad=-0.2)

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig4_imagination_rollout.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_taxonomy()
    make_fig2_pgm_comparison()
    make_fig3_rssm_architecture()
    make_fig4_imagination_rollout()
    print("Generated Figures 1-4 successfully in", OUT_DIR)
