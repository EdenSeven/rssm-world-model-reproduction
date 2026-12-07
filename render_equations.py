"""
Render crisp 300-DPI LaTeX display equations (STIX serif font) with right-aligned
numbering (1)-(10) for embedding seamlessly into the Word course paper.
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
    for fname, latex, num in EQUATIONS:
        fig = plt.figure(figsize=(7.2, 0.56), dpi=300)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.47, 0.5, latex, ha="center", va="center", fontsize=11.5, color="#111827")
        ax.text(0.98, 0.5, num, ha="right", va="center", fontsize=11.0, color="#111827")
        out_path = os.path.join(EQ_DIR, f"{fname}.png")
        plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    print(f"Rendered {len(EQUATIONS)} display equations into {EQ_DIR}")


if __name__ == "__main__":
    render_all()
