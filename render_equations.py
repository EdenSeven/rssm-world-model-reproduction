"""
DreamerV3 (Nature 2025) 论文核心数学公式高清渲染脚本（式 (1) ~ 式 (10)，300 DPI STIX 字体）。

【小白导读：这 10 个公式与 `rssm.py` 代码的一一对应关系】
- 式 (1) eq01：Symlog / Symexp 双向对数压缩变换           -> `rssm.py` 中 `symlog()` / `symexp()`
- 式 (2) eq02：GRU 确定性记忆 + Unimix 离散分类 + 直通梯度  -> `DreamerV3WorldModel._logits_to_unimix_probs` & `_sample_categorical_st`
- 式 (3) eq03：Two-Hot Symexp 分布交叉熵损失与期望还原      -> `TwoHotDist.loss()` & `TwoHotDist.mean()`
- 式 (4) eq04：DreamerV3 世界模型总损失                    -> `DreamerV3WorldModel.compute_loss()`
- 式 (5) eq05：Free Bits (1.0 nat) 非对称动力学/表征 KL     -> `compute_loss()` 中 `dyn_loss` / `rep_loss`
- 式 (6) eq06：潜空间想象中的 lambda-回报 V_lambda         -> `DreamerV3Agent._compute_lambda_returns()`
- 式 (7) eq07：5%–95% 百分位 EMA 回报归一化尺度 S          -> `ReturnNormalizer.update_and_get_scale()`
- 式 (8) eq08：尺度不变的 Actor 策略梯度优化目标           -> `DreamerV3Agent.train_step()` 中 `actor_loss`
- 式 (9) eq09：Two-Hot 分布回归 Critic 损失函数            -> `DreamerV3Agent.train_step()` 中 `critic_loss`
- 式 (10) eq10：开环 k 步观测预测 RMSE 与奖励决定系数 R^2  -> `evaluate_open_loop_rollout()`
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EQ_DIR = os.path.join(BASE_DIR, "equations")
os.makedirs(EQ_DIR, exist_ok=True)

EQUATIONS = [
    ("eq01", r"$\mathrm{symlog}(x)=\mathrm{sign}(x)\ln(|x|+1), \qquad \mathrm{symexp}(x)=\mathrm{sign}(x)\left(e^{|x|}-1\right)$", "(1)"),
    ("eq02", r"$h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}), \quad p_{\mathrm{unimix}} = (1-\epsilon)\,\mathrm{softmax}(l_t)+\frac{\epsilon}{C}, \quad z_t = \mathrm{onehot} + p - \mathrm{sg}(p)$", "(2)"),
    ("eq03", r"$\mathcal{L}_{\mathrm{TwoHot}}(l, y) = -\sum_{k=1}^{K} \mathrm{twohot}(\mathrm{symlog}(y))_k \ln \mathrm{softmax}(l)_k, \quad \hat{y} = \mathrm{symexp}\!\left(\sum_{k=1}^{K}\mathrm{softmax}(l)_k b_k\right)$", "(3)"),
    ("eq04", r"$\mathcal{L}_{\mathrm{WM}}(\theta) = \mathbb{E}_{q_\theta}\!\left[\frac{1}{T}\sum_{t=1}^{T}\left(w_o \|\mathrm{symlog}(o_t) - \hat{o}_t^{\mathrm{sym}}\|_2^2 + w_r \mathcal{L}_{\mathrm{TwoHot}}(l_t^r, r_t) + \beta_{\mathrm{dyn}}\mathcal{L}_{\mathrm{dyn}}^{(t)} + \beta_{\mathrm{rep}}\mathcal{L}_{\mathrm{rep}}^{(t)}\right)\right]$", "(4)"),
    ("eq05", r"$\mathcal{L}_{\mathrm{dyn}}^{(t)} = \max\!\left(c_{\mathrm{free}},\, D_{\mathrm{KL}}\!\left(\mathrm{sg}(q_\theta)\,\|\,p_\theta\right)\right), \qquad \mathcal{L}_{\mathrm{rep}}^{(t)} = \max\!\left(c_{\mathrm{free}},\, D_{\mathrm{KL}}\!\left(q_\theta\,\|\,\mathrm{sg}(p_\theta)\right)\right)$", "(5)"),
    ("eq06", r"$V_\lambda(\hat{s}_\tau) = \hat{r}_\tau + \gamma\left[(1-\lambda)\,v_{\bar{\phi}}(\hat{s}_{\tau+1}) + \lambda\,V_\lambda(\hat{s}_{\tau+1})\right], \quad V_\lambda(\hat{s}_{t+H}) = v_{\bar{\phi}}(\hat{s}_{t+H})$", "(6)"),
    ("eq07", r"$S = \max\!\left(1.0,\; \mathrm{EMA}_{0.99}\!\left(\mathrm{Per}_{95}(V_\lambda)\right) - \mathrm{EMA}_{0.99}\!\left(\mathrm{Per}_{5}(V_\lambda)\right)\right)$", "(7)"),
    ("eq08", r"$\mathcal{L}_{\mathrm{Actor}}(\psi) = -\mathbb{E}_{p_\theta, \pi_\psi}\!\left[\sum_{\tau=t}^{t+H-1} \gamma^{\tau-t}\left(\frac{V_\lambda(\hat{s}_\tau)}{S} + \eta\,\mathcal{H}(\pi_\psi(\cdot \mid \hat{s}_\tau))\right)\right]$", "(8)"),
    ("eq09", r"$\mathcal{L}_{\mathrm{Critic}}(\phi) = \mathbb{E}_{p_\theta, \pi_\psi}\!\left[\sum_{\tau=t}^{t+H-1} \gamma^{\tau-t}\,\mathcal{L}_{\mathrm{TwoHot}}\!\left(l_\phi^v(\hat{s}_\tau),\, \mathrm{sg}(V_\lambda(\hat{s}_\tau))\right)\right]$", "(9)"),
    ("eq10", r"$\mathrm{RMSE}(k) = \sqrt{\frac{1}{M\,d_o}\sum_{i=1}^{M}\left\|\hat{o}_{t_i+k} - o_{t_i+k}\right\|_2^2}, \qquad R^2 = 1 - \frac{\sum_{j}(r_j - \hat{r}_j)^2}{\sum_{j}(r_j - \bar{r})^2}$", "(10)"),
]


def render_all():
    """批量将 10 条 DreamerV3 核心数学公式渲染为 300 DPI 白底高清图片。"""
    for fname, latex, num in EQUATIONS:
        fig = plt.figure(figsize=(8.0, 0.58), dpi=300)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.465, 0.5, latex, ha="center", va="center", fontsize=10.6, color="#111827")
        ax.text(0.985, 0.5, num, ha="right", va="center", fontsize=10.5, color="#111827")
        out_path = os.path.join(EQ_DIR, f"{fname}.png")
        plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    print(f"Rendered {len(EQUATIONS)} DreamerV3 display equations into {EQ_DIR}")


if __name__ == "__main__":
    render_all()
