"""
论文实验结果图表绘制脚本（自动生成 图 5 ~ 图 11，300 DPI 高清 PNG）。

【小白导读：这个脚本画的每张图分别说明了什么？】
本脚本读取 `run_experiments.py` 跑出来的真实多随机种子日志 `results/experiment_results.json`，
计算“均值 ± 标准差”阴影带，并输出 7 张学术分析图到 `figures/` 目录：
- 图 5 (`fig5_ablation_arch.png`)：架构消融对比（完整 RSSM vs 纯确定 Det-RNN vs 纯随机 Stoch-SSM）；
- 图 6 (`fig6_ablation_kl.png`)：KL 平衡系数 alpha 消融（对比 0.5 / 0.8 / 0.95 对控制与预测的影响）；
- 图 7 (`fig7_ablation_horizon.png`)：做梦步长 Horizon H 消融（对比看 5 步、15 步、30 步的收益与耗时权衡）；
- 图 8 (`fig8_rollout_compounding.png`)：30 步纯开环想象轨迹对比 & 复合误差随步数 k 的增长曲线；
- 图 9 (`fig9_noise_robustness.png`)：POMDP 传感器噪声鲁棒性曲线（同噪声训练 vs 零样本噪声偏移）；
- 图 10 (`fig10_baseline_comparison.png`)：主方法横向对比（Dreamer-RSSM vs MLP-MBRL vs SAC vs PPO）；
- 图 11 (`fig11_control_visualization.png`)：倒立摆真实起摆与稳态控制物理轨迹可视化（角度/角速度/力矩/奖励）。
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
# 使用无界面后端 Agg（服务器/后台直接保存 PNG，不弹窗）
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 配置跨平台中文字体回退链与 STIX 数学公式字体，避免中文乱码或负号显示异常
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

# 统一各算法/模型的学术配色方案，保证全文所有图表颜色语义一致
COLORS = {
    "rssm": "#1E5AA8",      # Royal blue
    "det": "#D97706",       # Amber
    "stoch": "#DC2626",     # Crimson
    "SAC": "#059669",       # Emerald
    "PPO": "#7C3AED",       # Purple
    "MLP-MBRL": "#D97706",  # Amber
}


def load_results():
    """从 results/experiment_results.json 加载全部多随机种子实验日志。"""
    with open(RES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_curves(data, prefix, seeds=(0, 1, 2)):
    """
    聚合同一配置下多个随机种子的实验数据，计算均值（mean）和标准差（std）。
    这样画出来的学习曲线才会带有“阴影误差带”，体现实验结论的统计可靠性。
    """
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
    """统一坐标轴的学术风格：浅灰虚线网格 + 隐藏顶部和右侧边框。"""
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig5_ablation_arch(data):
    """图 5：架构消融实验（完整 RSSM vs 纯确定 Det-RNN vs 纯随机 Stoch-SSM），上排画回报，下排画 30 步开环误差。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    specs = [
        ("rssm", "完整 RSSM（确定性 $h_t$ + 随机 $z_t$）", COLORS["rssm"], "-", "o"),
        ("det", "纯确定性 Det-RNN（去除 $z_t$）", COLORS["det"], "--", "s"),
        ("stoch", "纯随机 Stoch-SSM（去除 $h_t$）", COLORS["stoch"], ":", "^"),
    ]

    for col, (mode, mtitle) in enumerate([("mdp", "MDP 基准（Pendulum-v1）"), ("pomdp", "POMDP 基准（隐藏角速度 + 含噪）")]):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        style_ax(ax_top)
        style_ax(ax_bot)

        for mtype, label, color, ls, mk in specs:
            agg = aggregate_curves(data, f"arch_{mode}_{mtype}")
            x = agg["steps"] / 1000.0
            ax_top.plot(x, agg["mean"], label=label, color=color, ls=ls, marker=mk, markersize=4.5, lw=2.0)
            ax_top.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=color, alpha=0.14)

            ks = np.arange(1, len(agg["rmse_mean"]) + 1)
            ax_bot.plot(ks, agg["rmse_mean"], label=label, color=color, ls=ls, lw=2.0)
            ax_bot.fill_between(ks, agg["rmse_mean"] - agg["rmse_std"], agg["rmse_mean"] + agg["rmse_std"], color=color, alpha=0.14)

        ax_top.set_title(f"({'a' if col==0 else 'b'}) {mtitle} — 策略回报曲线", fontsize=10, fontweight="bold")
        ax_top.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
        ax_top.set_ylabel("平均回合回报", fontsize=9)

        ax_bot.set_title(f"({'c' if col==0 else 'd'}) {mtitle} — 30 步开环预测误差", fontsize=10, fontweight="bold")
        ax_bot.set_xlabel("开环想象步长 $k$", fontsize=9)
        ax_bot.set_ylabel("观测重构 RMSE", fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, "fig5_ablation_arch.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig6_ablation_kl(data):
    """图 6：POMDP 环境下 KL 平衡系数 alpha ∈ {0.5, 0.8, 0.95} 消融（左：收敛曲线，右：负回报代价与 15 步 RMSE 双轴柱状图）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)
    alphas = [
        ("0.5", "kl_pomdp_a0.5", "$\\alpha=0.5$（标准对称 KL）", "#D97706", "--", "s"),
        ("0.8", "arch_pomdp_rssm", "$\\alpha=0.8$（DreamerV2 推荐）", "#1E5AA8", "-", "o"),
        ("0.95", "kl_pomdp_a0.95", "$\\alpha=0.95$（强先验单向约束）", "#7C3AED", ":", "^"),
    ]

    ax0, ax1 = axes
    style_ax(ax0)
    style_ax(ax1)

    labels_bar, finals, final_stds, rmse15s, rmse15_stds = [], [], [], [], []
    for a_str, pref, lbl, col, ls, mk in alphas:
        agg = aggregate_curves(data, pref)
        x = agg["steps"] / 1000.0
        ax0.plot(x, agg["mean"], label=lbl, color=col, ls=ls, marker=mk, markersize=4.5, lw=2.0)
        ax0.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=col, alpha=0.14)

        labels_bar.append(f"$\\alpha={a_str}$")
        finals.append(agg["final_mean"])
        final_stds.append(agg["final_std"])
        rmse15s.append(float(agg["rmse_mean"][14]))
        rmse15_stds.append(float(agg["rmse_std"][14]))

    ax0.set_title("(a) 不同 KL 平衡系数下的 POMDP 收敛曲线", fontsize=10, fontweight="bold")
    ax0.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
    ax0.set_ylabel("平均回合回报", fontsize=9)
    ax0.legend(fontsize=8.2, frameon=True, framealpha=0.92, loc="upper left")

    # Bar + twin axis for 15-step RMSE vs Final Return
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

    ax1.set_title("(b) KL 平衡对控制代价与开环预测精度的影响", fontsize=10, fontweight="bold")
    lines1, lbs1 = ax1.get_legend_handles_labels()
    lines2, lbs2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbs1 + lbs2, loc="upper center", fontsize=7.9, frameon=True, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig6_ablation_kl.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig7_ablation_horizon(data):
    """图 7：MDP 环境下想象步长 Horizon H ∈ {5, 15, 30} 消融（左：学习曲线，右：性能与 CPU 耗时权衡）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)
    hs = [
        ("5", "hor_mdp_H5", "$H=5$（短视野想象）", "#DC2626", "--", "s"),
        ("15", "arch_mdp_rssm", "$H=15$（标准视野，本文默认）", "#1E5AA8", "-", "o"),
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

    ax0.set_title("(a) 不同想象步长 $H$ 下的策略学习曲线", fontsize=10, fontweight="bold")
    ax0.set_xlabel(r"环境交互步数 ($\times 10^3$)", fontsize=9)
    ax0.set_ylabel("平均回合回报", fontsize=9)
    ax0.legend(fontsize=8.3, frameon=True, framealpha=0.92, loc="upper left")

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
    ax1.set_title("(b) 想象步长 $H$ 的性能与计算耗时权衡", fontsize=10, fontweight="bold")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig7_ablation_horizon.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig8_rollout_compounding(data):
    """图 8：30 步纯开环想象可视化（展示世界模型“蒙眼猜 30 步”的 cos/sin 轨迹、奖励预测一致性与复合误差增长）。"""
    item_mdp = data["arch_mdp_rssm_s0"]["rollout"]
    item_pomdp = data["arch_pomdp_rssm_s0"]["rollout"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), dpi=300)
    ks = np.arange(1, 31)

    # (a) MDP open-loop obs prediction vs ground truth (cos, sin)
    ax = axes[0, 0]
    style_ax(ax)
    to = np.asarray(item_mdp["sample_true_obs"])
    po = np.asarray(item_mdp["sample_pred_obs"])
    ax.plot(ks, to[:, 0], color="#1E5AA8", lw=2.0, label="真实 $\\cos\\theta$")
    ax.plot(ks, po[:, 0], color="#1E5AA8", lw=1.8, ls="--", marker="o", markersize=3, label="RSSM 想象 $\\cos\\theta$")
    ax.plot(ks, to[:, 1], color="#DC2626", lw=2.0, label="真实 $\\sin\\theta$")
    ax.plot(ks, po[:, 1], color="#DC2626", lw=1.8, ls="--", marker="^", markersize=3, label="RSSM 想象 $\\sin\\theta$")
    ax.set_ylim(-1.18, 0.85)
    ax.set_title("(a) MDP 30 步纯开环想象观测轨迹对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("状态分量值", fontsize=9)
    ax.legend(fontsize=7.8, ncol=2, frameon=True, framealpha=0.92, loc="upper left")

    # (b) POMDP open-loop obs prediction vs ground truth
    ax = axes[0, 1]
    style_ax(ax)
    to_p = np.asarray(item_pomdp["sample_true_obs"])
    po_p = np.asarray(item_pomdp["sample_pred_obs"])
    ax.plot(ks, to_p[:, 0], color="#1E5AA8", lw=2.0, label="含噪真实 $\\cos\\theta$")
    ax.plot(ks, po_p[:, 0], color="#1E5AA8", lw=1.8, ls="--", marker="o", markersize=3, label="RSSM 想象 $\\cos\\theta$")
    ax.plot(ks, to_p[:, 1], color="#DC2626", lw=2.0, label="含噪真实 $\\sin\\theta$")
    ax.plot(ks, po_p[:, 1], color="#DC2626", lw=1.8, ls="--", marker="^", markersize=3, label="RSSM 想象 $\\sin\\theta$")
    ax.set_ylim(-1.18, 0.92)
    ax.set_title("(b) POMDP 30 步纯开环想象观测轨迹对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("状态分量值", fontsize=9)
    ax.legend(fontsize=7.8, ncol=2, frameon=True, framealpha=0.92, loc="upper right")

    # (c) Open-loop reward prediction comparison (MDP & POMDP)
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

    # (d) Compounding RMSE growth curve (3-seed mean +/- std) on MDP vs POMDP
    ax = axes[1, 1]
    style_ax(ax)
    agg_m = aggregate_curves(data, "arch_mdp_rssm")
    agg_p = aggregate_curves(data, "arch_pomdp_rssm")
    ax.plot(ks, agg_m["rmse_mean"], color="#1E5AA8", lw=2.2, label="MDP 完整 RSSM")
    ax.fill_between(ks, agg_m["rmse_mean"] - agg_m["rmse_std"], agg_m["rmse_mean"] + agg_m["rmse_std"], color="#1E5AA8", alpha=0.16)
    ax.plot(ks, agg_p["rmse_mean"], color="#DC2626", lw=2.2, ls="--", label="POMDP 完整 RSSM")
    ax.fill_between(ks, agg_p["rmse_mean"] - agg_p["rmse_std"], agg_p["rmse_mean"] + agg_p["rmse_std"], color="#DC2626", alpha=0.16)
    ax.axvline(15, color="#64748B", ls=":", lw=1.3, label="默认想象训练步长 $H=15$")
    ax.set_title("(d) 复合误差随开环步长 $k$ 的累积演化", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("开环想象步数 $k$", fontsize=9)
    ax.set_ylabel("观测预测 RMSE", fontsize=9)
    ax.legend(fontsize=8.2, frameon=True, framealpha=0.92, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig8_rollout_compounding.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig9_noise_robustness(data):
    """图 9：POMDP 观测噪声敏感性分析（对比“同噪声下重新训练”与“训好模型直接零样本面对更强噪声”的表现）。"""
    sigs = [0.0, 0.05, 0.10, 0.20]
    matched_m, matched_s = [], []
    zshot_m, zshot_s = [], []

    for sig in sigs:
        if sig == 0.05:
            agg = aggregate_curves(data, "arch_pomdp_rssm", seeds=(0, 1, 2))
        else:
            agg = aggregate_curves(data, f"noise_pomdp_sig{sig}", seeds=(0, 1))
        matched_m.append(agg["final_mean"])
        matched_s.append(agg["final_std"])

        zs_vals = [data[f"arch_pomdp_rssm_s{s}"]["noise_shift"][str(sig)] for s in (0, 1, 2)]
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
    ax.set_title("POMDP 环境下观测噪声强度对 RSSM 策略性能的影响", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.8, frameon=True, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig9_noise_robustness.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig10_baseline_comparison(data):
    """图 10：主方法横向对比（Dreamer-RSSM vs MLP-MBRL vs SAC vs PPO），直观展示样本效率与 POMDP 记忆优势。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=300)
    methods = [
        ("arch_{mode}_rssm", "Dreamer-RSSM（本文复现）", COLORS["rssm"], "-", "o", 2.4),
        ("base_{mode}_MLP-MBRL", "MLP-MBRL（单步前馈世界模型）", COLORS["MLP-MBRL"], "--", "s", 1.9),
        ("base_{mode}_SAC", "SAC（离策略无模型基线）", COLORS["SAC"], "-.", "D", 1.9),
        ("base_{mode}_PPO", "PPO（在线无模型基线）", COLORS["PPO"], ":", "^", 1.9),
    ]

    for idx, (mode, title) in enumerate([
        ("mdp", "(a) MDP 基准（Pendulum-v1）样本效率对比"),
        ("pomdp", "(b) POMDP 基准（隐藏角速度 + 含噪）性能对比"),
    ]):
        ax = axes[idx]
        style_ax(ax)
        for pat, lbl, col, ls, mk, lw in methods:
            agg = aggregate_curves(data, pat.format(mode=mode))
            x = agg["steps"] / 1000.0
            ax.plot(x, agg["mean"], label=lbl, color=col, ls=ls, marker=mk, markersize=4.5, lw=lw)
            ax.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=col, alpha=0.14)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(r"真实环境交互步数 ($\times 10^3$)", fontsize=9)
        ax.set_ylabel("评估平均回合回报", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, "fig10_baseline_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig11_control_visualization(data):
    """图 11：倒立摆控制物理轨迹可视化（展示摆角 theta 如何从下垂甩起并稳在 0 rad、角速度、控制力矩与瞬时奖励演变）。"""
    t_mdp = data["arch_mdp_rssm_s0"]["sample_control_traj"]
    t_pomdp = data["arch_pomdp_rssm_s0"]["sample_control_traj"]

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
    make_fig5_ablation_arch(data)
    make_fig6_ablation_kl(data)
    make_fig7_ablation_horizon(data)
    make_fig8_rollout_compounding(data)
    make_fig9_noise_robustness(data)
    make_fig10_baseline_comparison(data)
    make_fig11_control_visualization(data)
    print("Generated all experimental Figures 5-11 successfully in", OUT_DIR)
