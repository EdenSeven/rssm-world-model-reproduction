"""
论文数学公式高清渲染脚本（生成 式 (1) ~ 式 (10)，300 DPI STIX 学术衬线字体）。

【小白导读：这 10 个公式与 `rssm.py` 代码的一一对应关系】
为了在 Word 论文中清晰展示数学推导，本脚本把论文里的 10 个核心公式渲染成带右对齐编号
的高清白底 PNG 图片保存到 `equations/` 目录。每个公式都直接对应 `rssm.py` 里的一段代码：
- 式 (1) eq01：确定性循环路径 h_t = f(h_{t-1}, z_{t-1}, a_{t-1})  -> 对应 `RSSMWorldModel.pre_gru` + `gru`
- 式 (2) eq02：后验分布 q(z_t | h_t, o_t) 与先验分布 p(z_t | h_t)  -> 对应 `post_net` 与 `prior_net`
- 式 (3) eq03：观测解码器 Dec(h_t, z_t) 与奖励预测器 Rew(h_t, z_t) -> 对应 `obs_decoder` 与 `rew_predictor`
- 式 (4) eq04：世界模型总损失（观测重建 + 奖励预测 + KL 散度）     -> 对应 `compute_loss`
- 式 (5) eq05：DreamerV2 KL 平衡 + Free Nats 公式                  -> 对应 `compute_loss` 中的 `kl_dyn` / `kl_rep`
- 式 (6) eq06：想象轨迹上的 lambda-回报 V_lambda 反向递推公式       -> 对应 `_compute_lambda_returns`
- 式 (7) eq07：Actor 策略优化目标（最大化折扣 lambda-回报 + 熵）    -> 对应 `train_step` 中的 `actor_loss`
- 式 (8) eq08：Critic 价值回归损失（拟合截断梯度的 V_lambda）       -> 对应 `train_step` 中的 `critic_loss`
- 式 (9) eq09：开环 k 步观测预测均方根误差 RMSE(k)                 -> 对应 `evaluate_open_loop_rollout`
- 式 (10) eq10：开环奖励预测决定系数 R^2                           -> 对应 `evaluate_open_loop_rollout`
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")  # 无界面后端，直接保存图片
import matplotlib.pyplot as plt

# 采用与 LaTeX 论文一致的 STIX 学术数学字体
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EQ_DIR = os.path.join(BASE_DIR, "equations")
os.makedirs(EQ_DIR, exist_ok=True)

# (文件名, LaTeX 数学字符串, 右对齐公式编号)
EQUATIONS = [
    ("eq01", r"$h_t = f_\theta(h_{t-1},\, z_{t-1},\, a_{t-1})$", "(1)"),
    ("eq02", r"$q_\theta(z_t \mid h_t, o_t) = \mathcal{N}(\mu_\theta^{\mathrm{post}},\, \mathrm{diag}(\sigma_\theta^{\mathrm{post}})^2), \quad p_\theta(z_t \mid h_t) = \mathcal{N}(\mu_\theta^{\mathrm{prior}},\, \mathrm{diag}(\sigma_\theta^{\mathrm{prior}})^2)$", "(2)"),
    ("eq03", r"$\hat{o}_t = \mathrm{Dec}_\theta(h_t, z_t), \qquad \hat{r}_t = \mathrm{Rew}_\theta(h_t, z_t)$", "(3)"),
    ("eq04", r"$\mathcal{L}_{\mathrm{WM}}(\theta) = \mathbb{E}_{q_\theta}\!\left[\frac{1}{T}\sum_{t=1}^{T}\left(w_o \|o_t - \hat{o}_t\|_2^2 + w_r \|r_t - \hat{r}_t\|_2^2 + \beta\,\mathcal{L}_{\mathrm{KL}}^{(t)}\right)\right]$", "(4)"),
    ("eq05", r"$\mathcal{L}_{\mathrm{KL}}^{(t)} = \alpha\,\max\!\left(c_{\mathrm{free}},\, D_{\mathrm{KL}}\!\left(\mathrm{sg}(q_\theta) \,\|\, p_\theta\right)\right) + (1-\alpha)\,\max\!\left(c_{\mathrm{free}},\, D_{\mathrm{KL}}\!\left(q_\theta \,\|\, \mathrm{sg}(p_\theta)\right)\right)$", "(5)"),
    ("eq06", r"$V_\lambda(\hat{s}_\tau) = \hat{r}_\tau + \gamma\left[(1-\lambda)\,v_{\bar{\phi}}(\hat{s}_{\tau+1}) + \lambda\,V_\lambda(\hat{s}_{\tau+1})\right], \quad V_\lambda(\hat{s}_{t+H}) = v_{\bar{\phi}}(\hat{s}_{t+H})$", "(6)"),
    ("eq07", r"$\mathcal{L}_{\mathrm{Actor}}(\psi) = -\mathbb{E}_{p_\theta, \pi_\psi}\!\left[\sum_{\tau=t}^{t+H-1} \gamma^{\tau-t}\left(V_\lambda(\hat{s}_\tau) + \eta\,\mathcal{H}(\pi_\psi(\cdot \mid \hat{s}_\tau))\right)\right]$", "(7)"),
    ("eq08", r"$\mathcal{L}_{\mathrm{Critic}}(\phi) = \mathbb{E}_{p_\theta, \pi_\psi}\!\left[\sum_{\tau=t}^{t+H-1} \gamma^{\tau-t}\left(v_\phi(\hat{s}_\tau) - \mathrm{sg}(V_\lambda(\hat{s}_\tau))\right)^2\right]$", "(8)"),
    ("eq09", r"$\mathrm{RMSE}(k) = \sqrt{\frac{1}{M\,d_o}\sum_{i=1}^{M}\left\|\hat{o}_{t_i+k} - o_{t_i+k}\right\|_2^2}$", "(9)"),
    ("eq10", r"$R^2 = 1 - \frac{\sum_{j}(r_j - \hat{r}_j)^2}{\sum_{j}(r_j - \bar{r})^2}$", "(10)"),
]


def render_all():
    """遍历 EQUATIONS 列表，将每条公式渲染并保存为 300 DPI PNG 图片。"""
    for fname, latex, num in EQUATIONS:
        fig = plt.figure(figsize=(7.2, 0.56), dpi=300)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        # 公式主体略微偏左居中（x=0.47），编号右对齐在最右侧（x=0.98）
        ax.text(0.47, 0.5, latex, ha="center", va="center", fontsize=11.5, color="#111827")
        ax.text(0.98, 0.5, num, ha="right", va="center", fontsize=11.0, color="#111827")
        out_path = os.path.join(EQ_DIR, f"{fname}.png")
        plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    print(f"Rendered {len(EQUATIONS)} display equations into {EQ_DIR}")


if __name__ == "__main__":
    render_all()
