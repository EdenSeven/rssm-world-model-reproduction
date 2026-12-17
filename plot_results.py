"""
DreamerV3 (Nature 2025) 论文实验结果图表绘制脚本（自动生成 图 5 ~ 图 11，300 DPI 高清 PNG）。

【小白导读：这 7 张真实实验图分别证明了 DreamerV3 的哪些核心结论？】
本脚本读取 `results/experiment_results.json` 中的全部真实多随机种子训练日志，
计算跨种子的均值与标准差阴影带，输出 7 张学术分析图到 `figures/` 目录：
- 图 5 (`fig5_ablation_components.png`)：DreamerV3 三大核心组件消融（在 POMDP 与 Scale-100x 上对比完整版 vs 去除 Symlog+TwoHot / Unimix离散 / 百分位归一化）；
- 图 6 (`fig6_ablation_freebits.png`)：Free Bits 自由比特阈值 ∈ {0.0, 1.0, 2.0} 对 POMDP 控制与开环预测的影响；
- 图 7 (`fig7_ablation_horizon.png`)：想象步长 Horizon H ∈ {5, 15, 30} 下的性能与 CPU 计算耗时权衡；
- 图 8 (`fig8_rollout_compounding.png`)：30 步纯开环想象观测轨迹、奖励预测 R^2 与复合误差 RMSE 曲线；
- 图 9 (`fig9_noise_robustness.png`)：POMDP 观测噪声鲁棒性曲线（同分布噪声训练 vs 零样本噪声偏移）；
- 图 10 (`fig10_baseline_comparison.png`)：三大基准（MDP / POMDP / Scale-100x）主方法对比：DreamerV3 (Nature 2025) vs DreamerV2 (2021) vs MLP-MBRL vs SAC vs PPO；
- 图 11 (`fig11_control_visualization.png`)：倒立摆真实起摆与稳态控制物理过程可视化（摆角/角速度/力矩/奖励）。
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC", "WenQuanYi Micro Hei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(BASE_DIR, "results", "experiment_results.json")
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {
    "DreamerV3": "#1E5AA8",   # 皇家蓝（主方法）
    "DreamerV2": "#0EA5E9",   # 天蓝（前代高斯对比）
    "MLP-MBRL": "#D97706",    # 琥珀橙
    "SAC": "#059669",         # 祖母绿
    "PPO": "#7C3AED",         # 紫罗兰
    "no_twohot": "#DC2626",   # 猩红
    "no_cat": "#D97706",      # 琥珀橙
    "no_percnorm": "#7C3AED", # 紫色
}


def load_results():
    """加载多随机种子实验日志 JSON。"""
    with open(RES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_curves(data, prefix, seeds=(0, 1, 2)):
    """聚合同一实验配置在多个随机种子上的曲线与最终指标（均值 ± 标准差）。"""
    curves = []
    steps = None
    finals = []
    rmses = []
    rew_r2s = []
    times = []
    for s in seeds:
        k = f"{prefix}_s{s}"
        if k not in data:
            continue
        item = data[k]
        steps = np.asarray(item["eval_steps"], dtype=float)
        curves.append(np.asarray(item["eval_returns"], dtype=float))
        finals.append(item["final_return_mean"])
        times.append(item["train_time_sec"])
        if "rollout" in item:
            rmses.append(np.asarray(item["rollout"]["rmse_curve"], dtype=float))
            rew_r2s.append(item["rollout"]["rew_r2"])
    arr = np.asarray(curves)
    out = {
        "steps": steps,
        "mean": np.mean(arr, axis=0),
        "std": np.std(arr, axis=0),
        "final_mean": float(np.mean(finals)),
        "final_std": float(np.std(finals)),
        "time_mean": float(np.mean(times)),
    }
    if rmses:
        r_arr = np.asarray(rmses)
        out["rmse_mean"] = np.mean(r_arr, axis=0)
        out["rmse_std"] = np.std(r_arr, axis=0)
        out["rew_r2_mean"] = float(np.mean(rew_r2s))
        out["rew_r2_std"] = float(np.std(rew_r2s))
    return out


def style_ax(ax):
    """统一坐标轴视觉风格：浅灰网格 + 去上右边框。"""
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig5_ablation_components(data):
    """图 5：DreamerV3 三大核心组件消融（在 POMDP 与 Scale-100x 上对比控制回报与开环预测）。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), dpi=300)
    specs = [
        ("dv3_{mode}_full", "完整 DreamerV3（Nature 2025）", COLORS["DreamerV3"], "-", "o"),
        ("abl_{mode}_no_twohot", "去除 Symlog + Two-Hot（改用 MSE）", COLORS["no_twohot"], "--", "s"),
        ("abl_{mode}_no_cat", "去除 Unimix 离散分类（改用高斯）", COLORS["no_cat"], "-.", "^"),
        ("abl_{mode}_no_percnorm", "去除 5%–95% 百分位归一化", COLORS["no_percnorm"], ":", "D"),
    ]

    for col, (mode, mtitle) in enumerate([
        ("pomdp", "POMDP 基准（隐藏角速度 + 含噪）"),
        ("scale100", "Scale-100× 基准（奖励放大 100 倍）"),
    ]):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        style_ax(ax_top)
        style_ax(ax_bot)

        for pat, label, color, ls, mk in specs:
            agg = aggregate_curves(data, pat.format(mode=mode))
            x = agg["steps"] / 1000.0
            ax_top.plot(x, agg["mean"], label=label, color=color, ls=ls, marker=mk, markersize=4.2, lw=2.0)
            ax_top.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=color, alpha=0.12)

            ks = np.arange(1, len(agg["rmse_mean"]) + 1)
            ax_bot.plot(ks, agg["rmse_mean"], label=label, color=color, ls=ls, lw=2.0)
            ax_bot.fill_between(ks, agg["rmse_mean"] - agg["rmse_std"], agg["rmse_mean"] + agg["rmse_std"], color=color, alpha=0.12)

        ax_top.set_title(f"({'a' if col==0 else 'b'}) {mtitle} — 策略回报曲线", fontsize=9.8, fontweight="bold")
        ax_top.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
        ax_top.set_ylabel("平均回合回报（原始物理尺度）", fontsize=8.8)

        ax_bot.set_title(f"({'c' if col==0 else 'd'}) {mtitle} — 30 步开环误差", fontsize=9.8, fontweight="bold")
        ax_bot.set_xlabel("开环想象步长 $k$", fontsize=9)
        ax_bot.set_ylabel("观测重构 RMSE", fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, "fig5_ablation_components.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig6_ablation_freebits(data):
    """图 6：POMDP 下 Free Bits 自由比特阈值 ∈ {0.0, 1.0, 2.0} 敏感性分析。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)
    fbs = [
        ("0.0", "fb_pomdp_f0.0", "Free Bits = 0.0（无下限约束）", "#DC2626", "--", "s"),
        ("1.0", "dv3_pomdp_full", "Free Bits = 1.0（DreamerV3 推荐）", "#1E5AA8", "-", "o"),
        ("2.0", "fb_pomdp_f2.0", "Free Bits = 2.0（强自由比特）", "#059669", "-.", "^"),
    ]

    ax0, ax1 = axes
    style_ax(ax0)
    style_ax(ax1)

    labels_bar, finals, final_stds, rmse15s, rmse15_stds = [], [], [], [], []
    for f_str, pref, lbl, col, ls, mk in fbs:
        agg = aggregate_curves(data, pref)
        x = agg["steps"] / 1000.0
        ax0.plot(x, agg["mean"], label=lbl, color=col, ls=ls, marker=mk, markersize=4.5, lw=2.0)
        ax0.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=col, alpha=0.14)

        labels_bar.append(f"$c_{{\\mathrm{{free}}}}={f_str}$")
        finals.append(agg["final_mean"])
        final_stds.append(agg["final_std"])
        rmse15s.append(float(agg["rmse_mean"][14]))
        rmse15_stds.append(float(agg["rmse_std"][14]))

    ax0.set_title("(a) 不同 Free Bits 阈值下的 POMDP 学习曲线", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
    ax0.set_ylabel("平均回合回报", fontsize=9)
    ax0.legend(fontsize=8.1, frameon=True, framealpha=0.92, loc="upper left")

    xs = np.arange(len(labels_bar))
    w = 0.36
    ax1.bar(xs - w / 2, [-v for v in finals], width=w, yerr=final_stds, capsize=4,
            color="#93C5FD", edgecolor="#1E5AA8", lw=1.2, label="最终负回报代价（越低越好）")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels_bar, fontsize=9)
    ax1.set_ylabel("负回报代价 ($-R$，越低越优)", fontsize=9, color="#1E5AA8")
    ax1.tick_params(axis="y", labelcolor="#1E5AA8")
    ax1.set_ylim(0, max([-v + s for v, s in zip(finals, final_stds)]) * 1.28)

    ax1_r = ax1.twinx()
    ax1_r.bar(xs + w / 2, rmse15s, width=w, yerr=rmse15_stds, capsize=4,
              color="#FDBA74", edgecolor="#C2410C", lw=1.2, label="15 步开环预测 RMSE（越低越好）")
    ax1_r.set_ylabel("15 步开环预测 RMSE", fontsize=9, color="#C2410C")
    ax1_r.tick_params(axis="y", labelcolor="#C2410C")
    ax1_r.set_ylim(0, max([r + s for r, s in zip(rmse15s, rmse15_stds)]) * 1.28)
    ax1_r.spines["top"].set_visible(False)

    ax1.set_title("(b) Free Bits 对控制代价与预测误差的权衡", fontsize=9.8, fontweight="bold")
    lines1, lbs1 = ax1.get_legend_handles_labels()
    lines2, lbs2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbs1 + lbs2, loc="upper center", fontsize=7.8, frameon=True, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig6_ablation_freebits.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig7_ablation_horizon(data):
    """图 7：MDP 下想象视野步长 H ∈ {5, 15, 30} 消融（性能 vs CPU 耗时）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)
    hs = [
        ("5", "hor_mdp_H5", "$H=5$（短视野想象）", "#DC2626", "--", "s"),
        ("15", "dv3_mdp_full", "$H=15$（DreamerV3 默认）", "#1E5AA8", "-", "o"),
        ("30", "hor_mdp_H30", "$H=30$（长视野想象）", "#059669", "-.", "^"),
    ]
    ax0, ax1 = axes
    style_ax(ax0)
    style_ax(ax1)

    h_labels, final_means, final_stds, times = [], [], [], []
    for h_str, pref, lbl, col, ls, mk in hs:
        agg = aggregate_curves(data, pref)
        x = agg["steps"] / 1000.0
        ax0.plot(x, agg["mean"], label=lbl, color=col, ls=ls, marker=mk, markersize=4.5, lw=2.0)
        ax0.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=col, alpha=0.14)
        h_labels.append(f"$H={h_str}$")
        final_means.append(agg["final_mean"])
        final_stds.append(agg["final_std"])
        times.append(agg["time_mean"])

    ax0.set_title("(a) 不同想象步长 $H$ 下的策略学习曲线", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
    ax0.set_ylabel("平均回合回报", fontsize=9)
    ax0.legend(fontsize=8.3, frameon=True, framealpha=0.92, loc="lower right")

    xs = np.arange(len(h_labels))
    w = 0.38
    ax1.bar(xs - w / 2, [-v for v in final_means], width=w, yerr=final_stds, capsize=4,
            color="#BFDBFE", edgecolor="#1E5AA8", lw=1.2, label="最终负回报代价 ($-R$)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(h_labels, fontsize=9)
    ax1.set_ylabel("负回报代价 ($-R$，越低越优)", fontsize=9, color="#1E5AA8")
    ax1.tick_params(axis="y", labelcolor="#1E5AA8")

    ax1_r = ax1.twinx()
    ax1_r.plot(xs + w / 2, times, color="#DC2626", marker="D", lw=2.2, markersize=6, label="单次训练耗时 (s)")
    ax1_r.set_ylabel("CPU 训练总耗时 (s)", fontsize=9, color="#DC2626")
    ax1_r.tick_params(axis="y", labelcolor="#DC2626")
    ax1_r.spines["top"].set_visible(False)
    ax1.set_title("(b) 想象步长 $H$ 的性能与计算耗时权衡", fontsize=9.8, fontweight="bold")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig7_ablation_horizon.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig8_rollout_compounding(data):
    """图 8：30 步纯开环想象观测轨迹、奖励一致性与复合误差曲线。"""
    item_mdp = data["dv3_mdp_full_s0"]["rollout"]
    item_pomdp = data["dv3_pomdp_full_s0"]["rollout"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), dpi=300)
    ks = np.arange(1, 31)

    ax = axes[0, 0]
    style_ax(ax)
    to = np.asarray(item_mdp["sample_true_obs"])
    po = np.asarray(item_mdp["sample_pred_obs"])
    ax.plot(ks, to[:, 0], color="#1E5AA8", lw=2.0, label="真实 $\\cos\\theta$")
    ax.plot(ks, po[:, 0], color="#1E5AA8", lw=1.8, ls="--", marker="o", markersize=3, label="DreamerV3 想象 $\\cos\\theta$")
    ax.plot(ks, to[:, 1], color="#DC2626", lw=2.0, label="真实 $\\sin\\theta$")
    ax.plot(ks, po[:, 1], color="#DC2626", lw=1.8, ls="--", marker="^", markersize=3, label="DreamerV3 想象 $\\sin\\theta$")
    ax.set_ylim(-1.25, 1.25)
    ax.set_title("(a) MDP 30 步纯开环想象观测轨迹对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("状态分量值", fontsize=9)
    ax.legend(fontsize=7.6, ncol=2, frameon=True, framealpha=0.92, loc="upper left")

    ax = axes[0, 1]
    style_ax(ax)
    to_p = np.asarray(item_pomdp["sample_true_obs"])
    po_p = np.asarray(item_pomdp["sample_pred_obs"])
    ax.plot(ks, to_p[:, 0], color="#1E5AA8", lw=2.0, label="含噪真实 $\\cos\\theta$")
    ax.plot(ks, po_p[:, 0], color="#1E5AA8", lw=1.8, ls="--", marker="o", markersize=3, label="DreamerV3 想象 $\\cos\\theta$")
    ax.plot(ks, to_p[:, 1], color="#DC2626", lw=2.0, label="含噪真实 $\\sin\\theta$")
    ax.plot(ks, po_p[:, 1], color="#DC2626", lw=1.8, ls="--", marker="^", markersize=3, label="DreamerV3 想象 $\\sin\\theta$")
    ax.set_ylim(-1.25, 1.25)
    ax.set_title("(b) POMDP 30 步纯开环想象观测轨迹对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("状态分量值", fontsize=9)
    ax.legend(fontsize=7.6, ncol=2, frameon=True, framealpha=0.92, loc="upper right")

    ax = axes[1, 0]
    style_ax(ax)
    tr_m = np.asarray(item_mdp["sample_true_rew"])
    pr_m = np.asarray(item_mdp["sample_pred_rew"])
    tr_p = np.asarray(item_pomdp["sample_true_rew"])
    pr_p = np.asarray(item_pomdp["sample_pred_rew"])
    ax.plot(ks, tr_m, color="#1E5AA8", lw=2.0, label="MDP 真实奖励")
    ax.plot(ks, pr_m, color="#1E5AA8", lw=1.8, ls="--", label=f"MDP 想象奖励 ($R^2={item_mdp['rew_r2']:.3f}$)")
    ax.plot(ks, tr_p, color="#059669", lw=2.0, label="POMDP 真实奖励")
    ax.plot(ks, pr_p, color="#059669", lw=1.8, ls="--", label=f"POMDP 想象奖励 ($R^2={item_pomdp['rew_r2']:.3f}$)")
    ymin = min(tr_m.min(), pr_m.min(), tr_p.min(), pr_p.min())
    ymax = max(tr_m.max(), pr_m.max(), tr_p.max(), pr_p.max())
    ax.set_ylim(ymin - 0.35, ymax + 1.35)
    ax.set_title("(c) 开环想象奖励预测一致性对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("单步奖励 $r_t$", fontsize=9)
    ax.legend(fontsize=7.6, ncol=2, frameon=True, framealpha=0.94, loc="upper center")

    ax = axes[1, 1]
    style_ax(ax)
    agg_m = aggregate_curves(data, "dv3_mdp_full")
    agg_p = aggregate_curves(data, "dv3_pomdp_full")
    ax.plot(ks, agg_m["rmse_mean"], color="#1E5AA8", lw=2.2, label="MDP 完整 DreamerV3")
    ax.fill_between(ks, agg_m["rmse_mean"] - agg_m["rmse_std"], agg_m["rmse_mean"] + agg_m["rmse_std"], color="#1E5AA8", alpha=0.16)
    ax.plot(ks, agg_p["rmse_mean"], color="#DC2626", lw=2.2, ls="--", label="POMDP 完整 DreamerV3")
    ax.fill_between(ks, agg_p["rmse_mean"] - agg_p["rmse_std"], agg_p["rmse_mean"] + agg_p["rmse_std"], color="#DC2626", alpha=0.16)
    ax.axvline(15, color="#64748B", ls=":", lw=1.3, label="想象训练步长 $H=15$")
    ax.set_title("(d) 复合误差随开环步长 $k$ 的累积演化", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("观测预测 RMSE", fontsize=9)
    ax.legend(fontsize=8.2, frameon=True, framealpha=0.92, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig8_rollout_compounding.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig9_noise_robustness(data):
    """图 9：POMDP 观测噪声鲁棒性分析（同分布噪声重训 vs 零样本噪声偏移）。"""
    sigs = [0.0, 0.05, 0.10, 0.20]
    matched_m, matched_s = [], []
    zshot_m, zshot_s = [], []

    for sig in sigs:
        if sig == 0.05:
            agg = aggregate_curves(data, "dv3_pomdp_full", seeds=(0, 1, 2))
        else:
            agg = aggregate_curves(data, f"noise_pomdp_sig{sig}", seeds=(0, 1))
        matched_m.append(agg["final_mean"])
        matched_s.append(agg["final_std"])

        zs_vals = [data[f"dv3_pomdp_full_s{s}"]["noise_shift"][str(sig)] for s in (0, 1, 2)]
        zshot_m.append(float(np.mean(zs_vals)))
        zshot_s.append(float(np.std(zs_vals)))

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=300)
    style_ax(ax)
    ax.errorbar(sigs, matched_m, yerr=matched_s, color="#1E5AA8", marker="o", lw=2.2, markersize=6.5, capsize=4,
                label="同分布噪声训练与评估（Matched Noise）")
    ax.errorbar(sigs, zshot_m, yerr=zshot_s, color="#DC2626", marker="s", ls="--", lw=2.2, markersize=6.5, capsize=4,
                label="零样本噪声偏移评估（$\\sigma_{\\mathrm{train}}=0.05$ 模型泛化）")
    ax.set_xticks(sigs)
    ax.set_xticklabels([f"$\\sigma={s:.2f}$" for s in sigs], fontsize=9.5)
    ax.set_xlabel("传感器观测高斯噪声标准差 $\\sigma_{\\mathrm{obs}}$", fontsize=9.5)
    ax.set_ylabel("测试平均回合回报（越高越优）", fontsize=9.5)
    ax.set_title("POMDP 环境下观测噪声强度对 DreamerV3 策略性能的影响", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.6, frameon=True, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig9_noise_robustness.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig10_baseline_comparison(data):
    """图 10：三大基准主方法对比（MDP / POMDP / Scale-100x），对比 DreamerV3 与 DreamerV2/MLP-MBRL/SAC/PPO。"""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), dpi=300)
    methods = [
        ("dv3_{mode}_full", "DreamerV3 (Nature 2025)", COLORS["DreamerV3"], "-", "o", 2.4),
        ("base_{mode}_DreamerV2", "DreamerV2 (2021 高斯基线)", COLORS["DreamerV2"], "--", "v", 1.9),
        ("base_{mode}_MLP-MBRL", "MLP-MBRL (前馈世界模型)", COLORS["MLP-MBRL"], "-.", "s", 1.8),
        ("base_{mode}_SAC", "SAC (离策略无模型)", COLORS["SAC"], ":", "D", 1.8),
        ("base_{mode}_PPO", "PPO (在线无模型)", COLORS["PPO"], ":", "^", 1.8),
    ]

    for idx, (mode, title) in enumerate([
        ("mdp", "(a) MDP 基准（全观测样本效率）"),
        ("pomdp", "(b) POMDP 基准（隐藏角速度 + 含噪）"),
        ("scale100", "(c) Scale-100× 基准（奖励放大 100 倍）"),
    ]):
        ax = axes[idx]
        style_ax(ax)
        for pat, lbl, col, ls, mk, lw in methods:
            agg = aggregate_curves(data, pat.format(mode=mode))
            x = agg["steps"] / 1000.0
            ax.plot(x, agg["mean"], label=lbl, color=col, ls=ls, marker=mk, markersize=4.0, lw=lw)
            ax.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=col, alpha=0.11)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel(r"真实环境交互步数 ($\times 10^3$)", fontsize=9)
        if idx == 0:
            ax.set_ylabel("评估平均回合回报（原始尺度）", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, "fig10_baseline_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig11_control_visualization(data):
    """图 11：DreamerV3 倒立摆真实起摆与稳态控制物理轨迹可视化。"""
    t_mdp = data["dv3_mdp_full_s0"]["sample_control_traj"]
    t_pomdp = data["dv3_pomdp_full_s0"]["sample_control_traj"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), dpi=300)

    for col, (traj, label_env) in enumerate([
        (t_mdp, f"MDP 基准（回报 = {t_mdp['return']:.1f}）"),
        (t_pomdp, f"POMDP 基准（回报 = {t_pomdp['return']:.1f}）"),
    ]):
        states = np.asarray(traj["true_states"])
        acts = np.asarray(traj["acts"]).squeeze(-1)
        rews = np.asarray(traj["rews"])
        ts = np.arange(len(rews))
        theta = np.arctan2(states[:, 1], states[:, 0])
        theta_dot = states[:, 2]

        ax0 = axes[0, col]
        style_ax(ax0)
        ax0.plot(ts, theta, color="#1E5AA8", lw=2.0, label="摆角 $\\theta$ (rad)")
        ax0.axhline(0.0, color="#16A34A", ls="--", lw=1.2, alpha=0.8, label="目标直立角 $\\theta=0$")
        ax0_r = ax0.twinx()
        ax0_r.plot(ts, theta_dot, color="#D97706", lw=1.5, alpha=0.85, ls="-.", label="角速度 $\\dot{\\theta}$ (rad/s)")
        ax0_r.spines["top"].set_visible(False)
        ax0_r.set_ylabel("角速度 $\\dot{\\theta}$ (rad/s)", fontsize=8.8, color="#D97706")
        ax0.set_ylabel("摆角 $\\theta$ (rad)", fontsize=8.8, color="#1E5AA8")
        ax0.set_xlabel("控制时间步 $t$", fontsize=8.8)
        ax0.set_title(f"({'a' if col==0 else 'b'}) {label_env} — 起摆与稳态角轨迹", fontsize=9.6, fontweight="bold")
        l1, lb1 = ax0.get_legend_handles_labels()
        l2, lb2 = ax0_r.get_legend_handles_labels()
        ax0.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

        ax1 = axes[1, col]
        style_ax(ax1)
        ax1.plot(ts, acts, color="#7C3AED", lw=1.7, label="控制力矩 $a_t$ (N·m)")
        ax1_r = ax1.twinx()
        ax1_r.plot(ts, rews, color="#059669", lw=1.8, alpha=0.9, label="瞬时奖励 $r_t$")
        ax1_r.spines["top"].set_visible(False)
        ax1_r.set_ylabel("瞬时奖励 $r_t$", fontsize=8.8, color="#059669")
        ax1.set_ylabel("控制力矩 $a_t$", fontsize=8.8, color="#7C3AED")
        ax1.set_xlabel("控制时间步 $t$", fontsize=8.8)
        ax1.set_title(f"({'c' if col==0 else 'd'}) {label_env} — 控制输入与奖励演化", fontsize=9.6, fontweight="bold")
        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax1_r.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig11_control_visualization.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    data = load_results()
    make_fig5_ablation_components(data)
    make_fig6_ablation_freebits(data)
    make_fig7_ablation_horizon(data)
    make_fig8_rollout_compounding(data)
    make_fig9_noise_robustness(data)
    make_fig10_baseline_comparison(data)
    make_fig11_control_visualization(data)
    print("Generated all DreamerV3 Figures 5-11 successfully in", OUT_DIR)
