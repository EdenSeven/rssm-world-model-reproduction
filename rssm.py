"""
DreamerV3 (Nature 2025) 世界模型完整 PyTorch 复现。
对应论文：Hafner et al., "Mastering diverse control tasks through world models", Nature, 2025, 640: 647-653.

================================================================================
【小白导读：2025 年 Nature 正刊 DreamerV3 到底比早期的 DreamerV1/V2 强在哪？】
================================================================================
早期的世界模型（DreamerV1/V2）虽然能“在脑海里做梦学策略”，但非常娇气：换一个游戏、或者把
奖励放大 100 倍，原本调好的超参数就会当场崩溃（梯度爆炸或后验坍塌）。
DreamerV3 的核心使命就是**“一套超参数通吃万物（Fixed Hyperparameters Across Domains）”**。
它靠以下五大“黑科技”实现了真正的尺度不变性与稳健训练，本文件已将其全部完整复现：

1. **Symlog / Symexp 双向对数压缩变换** (`symlog`, `symexp`)：
   - 不管环境里的观测或奖励是 0.01 还是 100,000，先用 `symlog(x) = sign(x) * ln(1 + |x|)`
     把大数温柔地压扁（同时保留正负号和 0 附近的线性精度），预测完再用 `symexp` 还原。
     彻底告别人工手调 `reward_scale`！

2. **Two-Hot Symexp 分布回归** (`TwoHotDist`)：
   - 传统神经网络用 MSE（均方误差）直接预测数值，数值大时梯度直接炸掉；
   - DreamerV3 把奖励预测器和 Critic 改造成“分类问题”：在 Symlog 空间里均匀摆 81 个刻度桶，
     把目标值按线性插值分摊到相邻的两个桶里（Two-Hot 编码），用交叉熵损失训练！
     交叉熵梯度永远有界，对异常大数值和剧烈变化极其鲁棒。

3. **离散分类潜状态 + 1% Unimix 均匀混合 + 直通梯度 (Straight-Through)**：
   - DreamerV1 用连续高斯分布作为随机状态 z_t；DreamerV3 改用 **多个离散分类分布**
     （如 8 组 × 每组 8 类 = 64 维稀疏 One-Hot 向量），能表达多模态跳变且不容易退化；
   - **Unimix（1% 均匀混合）**：强制给每个类别保留至少 1% 的最低概率，防止某个类别概率跌成 0
     导致 KL 散度无穷大；
   - **直通梯度估计器（STE）**：离散采样本来不可导，利用 `z = one_hot + probs - probs.detach()`
     把梯度偷偷透传回概率网络，让“梦境反向传播”继续丝滑工作！

4. **Free Bits（自由比特）+ 非对称 KL 损失（beta_dyn=1.0, beta_rep=0.1）**：
   - 将 KL 拆分为动力学损失（训练先验追赶后验，权重 1.0）和表征损失（温和约束后验，权重 0.1），
     并用 `max(1.0, KL)` 设置 1.0 nat 自由比特容忍度，避免隐空间“躺平坍塌”。

5. **5%–95% 百分位指数滑动平均回报归一化** (`ReturnNormalizer`)：
   - 不同任务的回报区间千差万别（有的 [-10, 0]，有的 [-160000, 0]）。
     DreamerV3 动态追踪想象回报的第 5% 到第 95% 分位距 `S = max(1, P95 - P5)` 来缩放 Actor 梯度，
     保证策略熵正则系数 `eta = 3e-4` 在任何尺度下都有恰到好处的探索力度！

此外，为了支持严谨的消融实验，本代码还内置了三大一键开关：
- `use_categorical`：True=DreamerV3 离散 Unimix 分类潜状态；False=DreamerV2 连续高斯潜状态
- `use_symlog_twohot`：True=DreamerV3 Symlog+TwoHot 分布回归；False=原始 MSE 标量回归
- `use_perc_norm`：True=5%-95% 百分位归一化；False=直接用未归一化回报训练 Actor
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 第一部分：DreamerV3 核心数学工具（Symlog / Symexp / Two-Hot 分布 / RMSNorm）
# ==============================================================================


def symlog(x: torch.Tensor) -> torch.Tensor:
    """
    对称对数压缩函数：symlog(x) = sign(x) * ln(1 + |x|)。
    【小白理解】：
    - 当 |x| 很小（接近 0）时，symlog(x) ≈ x，保持精细分辨率；
    - 当 |x| 很大（如 100 倍放大后的 -160000）时，symlog(-160000) ≈ -11.98，
      数值瞬间被安全压缩到十几以内，彻底消灭梯度爆炸！
    """
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """
    symlog 的精确反函数：symexp(x) = sign(x) * (exp(|x|) - 1)。
    用于把神经网络在 Symlog 空间预测出的结果还原回真实物理尺度。
    """
    return torch.sign(x) * torch.expm1(torch.abs(x))


class TwoHotDist(nn.Module):
    """
    DreamerV3 (Nature 2025) 核心创新之一：Symlog Two-Hot 离散分布回归器。

    【小白导读：为什么不用 MSE 直接回归标量，而要搞这么个 Two-Hot 桶？】
    假设你要预测一个未知范围的得分（可能 -5，也可能 -50000）：
    - 用 MSE 直接猜数字，猜错 -50000 时损失高达 25 亿，一步反向传播就把网络权重炸飞；
    - Two-Hot 的做法是：在 Symlog 空间 [-20, +20] 上均匀放置 81 个固定“刻度桶”。
      任何真实值 y_raw 先经过 symlog 变成 y，比如 y = -7.3，正好落在 -7.5 和 -7.0 两个桶之间，
      我们就给 -7.5 桶分配权重 0.6，给 -7.0 桶分配权重 0.4（加起来等于 1，只有两个非零元素，
      故名 Two-Hot！）。训练时直接用稳定的交叉熵损失让网络预测 81 个桶的概率分布！
    - 预测期望值时，只需把每个桶的概率乘以它对应的真实数值 `symexp(bin)` 再求和即可，全程可导！
    """

    def __init__(self, num_bins: int = 41, low: float = -20.0, high: float = 20.0):
        super().__init__()
        self.num_bins = num_bins
        self.low = float(low)
        self.high = float(high)
        self.bin_step = (self.high - self.low) / (num_bins - 1)

        # 注册为 buffer：不参与梯度更新，但会随模型自动同步设备（CPU/GPU）
        bins = torch.linspace(self.low, self.high, num_bins, dtype=torch.float32)
        self.register_buffer("bins", bins)

    def encode(self, target_raw: torch.Tensor) -> torch.Tensor:
        """
        将原始真实标量 target_raw (形状 ..., 1) 编码为 Two-Hot 软概率标签 (形状 ..., num_bins)。
        """
        # 先用 symlog 压缩，并限制在 [low, high] 桶范围内
        y = torch.clamp(symlog(target_raw.squeeze(-1)), self.low, self.high)
        # 计算连续下标位置 pos ∈ [0, num_bins - 1]
        pos = (y - self.low) / self.bin_step
        below = torch.floor(pos).long()
        above = torch.clamp(below + 1, max=self.num_bins - 1)
        below = torch.clamp(below, max=self.num_bins - 1)

        # 线性插值分配权重：离哪个桶近，哪个桶分到的权重就大
        w_above = pos - below.to(pos.dtype)
        w_below = 1.0 - w_above

        target = torch.zeros(*y.shape, self.num_bins, device=y.device, dtype=y.dtype)
        target.scatter_add_(-1, below.unsqueeze(-1), w_below.unsqueeze(-1))
        target.scatter_add_(-1, above.unsqueeze(-1), w_above.unsqueeze(-1))
        return target

    def loss(self, logits: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        """
        计算 Two-Hot 交叉熵损失，返回逐样本损失张量（去掉最后一维，形状与 target_raw[..., 0] 相同）。
        """
        target_probs = self.encode(target_raw)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(target_probs * log_probs).sum(dim=-1)

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        """
        根据网络输出的分布 logits，先在 Symlog 空间计算期望位置，再用 symexp 还原到真实物理空间 (形状 ..., 1)。
        这样做不仅数学上与 Two-Hot 线性插值严格自洽（sum(twohot(y)*bins) == symlog(y)），
        而且彻底免疫 [-20, 20] 边缘桶 symexp(20)≈4.85e8 在短程训练初期导致的数值尖峰！
        """
        probs = F.softmax(logits, dim=-1)
        return symexp((probs * self.bins).sum(dim=-1, keepdim=True))


class RMSNorm(nn.Module):
    """
    均方根层归一化（Root Mean Square Layer Normalization）。
    DreamerV3 用 `RMSNorm + SiLU` 取代了早期 DreamerV1/V2 的无归一化 `ELU`，
    能有效防止隐藏层激活值随输入尺度剧烈漂移，计算也比标准 LayerNorm 更轻量。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def dreamer_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dim: int,
    layers: int = 2,
    use_rmsnorm: bool = True,
) -> nn.Sequential:
    """
    构建 DreamerV3 风格的多层感知机（Linear -> RMSNorm -> SiLU）。
    当作为消融对比模式（关闭归一化）时，则退化为标准 Linear -> ELU。
    """
    mods: List[nn.Module] = []
    d = in_dim
    for _ in range(layers):
        mods.append(nn.Linear(d, hidden_dim))
        if use_rmsnorm:
            mods.append(RMSNorm(hidden_dim))
            mods.append(nn.SiLU())
        else:
            mods.append(nn.ELU())
        d = hidden_dim
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


# 保留 mlp 别名，方便 baselines.py 直接复用基础 MLP 构造工具
def mlp(in_dim: int, out_dim: int, hidden_dim: int, layers: int = 2) -> nn.Sequential:
    return dreamer_mlp(in_dim, out_dim, hidden_dim, layers=layers, use_rmsnorm=False)


# ==============================================================================
# 第二部分：DreamerV3 配置类与经验回放池
# ==============================================================================


@dataclass
class DreamerV3Config:
    """
    DreamerV3 (Nature 2025) 统一固定超参数配置。
    【核心特点】：注意这里完全没有人工针对特定任务的 `reward_scale`！
    无论是普通奖励、隐藏速度含噪 POMDP，还是奖励放大 100 倍的 Scale-100x，全程使用完全一致的参数！
    """

    # ---------- 环境接口维度 ----------
    obs_dim: int = 3
    act_dim: int = 1
    act_limit: float = 2.0

    # ---------- DreamerV3 潜空间与网络结构维度 ----------
    deter_dim: int = 48       # 确定性循环记忆 h_t 维度（GRU 隐藏大小）
    stoch_groups: int = 8     # 离散随机状态的组数 G（8 组 × 8 类 = 64 维 One-Hot 拼接向量，提供 24-bit 信息容量）
    stoch_classes: int = 8    # 每组包含的离散类别数 C
    gauss_dim: int = 16       # 当消融开关关闭离散分布（use_categorical=False）时，退化为连续高斯维度
    hidden_dim: int = 48      # MLP 隐藏层宽度（兼顾 CPU 速度与表达能力）
    unimix_ratio: float = 0.01  # Unimix 均匀混合比例（1%），防止概率坍塌至 0

    # ---------- DreamerV3 核心机制消融开关 ----------
    use_categorical: bool = True    # True=离散 Unimix 分类状态 (V3)；False=连续高斯状态 (V2)
    use_symlog_twohot: bool = True  # True=Symlog 编码 + Two-Hot 分布回归 (V3)；False=直接 MSE 标量回归
    use_perc_norm: bool = True      # True=5%-95% 百分位 EMA 回报归一化 (V3)；False=无归一化
    use_rmsnorm: bool = True        # True=RMSNorm + SiLU (V3)；False=无归一化 + ELU

    # ---------- Two-Hot 桶设置 ----------
    num_bins: int = 41        # Symlog 空间桶数量（步长 1.0，覆盖 [-20, 20]）
    bin_low: float = -20.0    # 桶下界（对应真实值约 -4.85 亿）
    bin_high: float = 20.0    # 桶上界（对应真实值约 +4.85 亿）

    # ---------- 世界模型损失权重（严格对齐 Nature 2025 1.0 : 0.1 非对称配比） ----------
    obs_weight: float = 2.0   # 观测重建损失权重
    rew_weight: float = 1.0   # 奖励预测损失权重
    beta_dyn: float = 1.0     # 动力学损失权重（让先验 p 去追赶后验 q）
    beta_rep: float = 0.1     # 表征损失权重（轻微规范后验 q 靠近先验 p）
    free_bits: float = 1.0    # Free Bits 自由比特阈值（1.0 nat），允许模型保留基本隐信息容量

    # ---------- 潜空间想象与 Actor-Critic 参数 ----------
    horizon: int = 15         # 脑内想象视野 H=15 步
    gamma: float = 0.99       # 折扣因子
    lam: float = 0.95         # lambda-回报平滑系数
    wm_lr: float = 1.5e-3     # 世界模型学习率
    actor_lr: float = 8.0e-4  # Actor 策略网络学习率
    critic_lr: float = 1.0e-3 # Critic 价值网络学习率
    actor_entropy_scale: float = 3e-4  # DreamerV3 论文固定策略熵权重 eta = 3e-4
    grad_clip: float = 10.0   # 梯度裁剪阈值
    target_tau: float = 0.02  # 目标 Critic EMA 更新速率
    ac_steps_per_wm: int = 2  # 每更新 1 次世界模型，在梦境中更新 2 次 Actor-Critic

    # ---------- 批次与序列采样 ----------
    batch_size: int = 20
    seq_len: int = 20
    imag_batch: int = 40


# 兼容别名
RSSMConfig = DreamerV3Config


class EpisodeReplayBuffer:
    """
    回合级经验回放池：按完整回合存储轨迹 (obs, acts, rews)，采样时切出连续片段 (B, T, D)。
    """

    def __init__(self, obs_dim: int, act_dim: int, max_episodes: int = 500):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_episodes = max_episodes
        self.episodes: List[Dict[str, np.ndarray]] = []

    def add_episode(self, obs: np.ndarray, acts: np.ndarray, rews: np.ndarray) -> None:
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(
            {
                "obs": np.asarray(obs, dtype=np.float32),
                "acts": np.asarray(acts, dtype=np.float32),
                "rews": np.asarray(rews, dtype=np.float32),
            }
        )

    def __len__(self) -> int:
        return len(self.episodes)

    def sample_sequences(
        self, batch_size: int, seq_len: int, rng: np.random.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_eps = len(self.episodes)
        obs_b = np.zeros((batch_size, seq_len, self.obs_dim), dtype=np.float32)
        act_b = np.zeros((batch_size, seq_len, self.act_dim), dtype=np.float32)
        rew_b = np.zeros((batch_size, seq_len, 1), dtype=np.float32)

        for i in range(batch_size):
            ep = self.episodes[int(rng.integers(0, n_eps))]
            T = ep["obs"].shape[0]
            start = int(rng.integers(0, max(1, T - seq_len + 1)))
            end = start + seq_len
            obs_b[i] = ep["obs"][start:end]
            act_b[i] = ep["acts"][start:end]
            rew_b[i, :, 0] = ep["rews"][start:end]

        return (
            torch.from_numpy(obs_b),
            torch.from_numpy(act_b),
            torch.from_numpy(rew_b),
        )


# ==============================================================================
# 第三部分：DreamerV3 离散循环状态空间模型（RSSM World Model）
# ==============================================================================


class DreamerV3WorldModel(nn.Module):
    """
    DreamerV3 (Nature 2025) 世界模型核心架构。

    模型包含四大部件：
    1. Encoder：将原始（或 Symlog 压缩后的）观测 o_t 映射成特征 e_t；
    2. Deterministic GRU：维护历史连贯记忆 h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})；
    3. Representation & Dynamics Heads（后验 q 与先验 p）：
       - 默认（DreamerV3）：输出 G×C 组离散分类概率（带 1% Unimix），通过直通梯度采样 One-Hot；
       - 消融（DreamerV2 对比）：输出连续高斯均值与方差，通过重参数化采样；
    4. Decoder & Reward Head：
       - Decoder 重建 Symlog 空间观测；
       - Reward Head 输出 81 维 Two-Hot 桶分布（默认）或标量（消融）。
    """

    def __init__(self, cfg: DreamerV3Config):
        super().__init__()
        self.cfg = cfg
        self.deter_dim = cfg.deter_dim
        self.stoch_groups = cfg.stoch_groups
        self.stoch_classes = cfg.stoch_classes

        # 根据是否开启离散分类状态，确定随机状态 z_t 的向量总维度
        if cfg.use_categorical:
            self.stoch_dim = cfg.stoch_groups * cfg.stoch_classes
            dist_out_dim = self.stoch_dim
        else:
            self.stoch_dim = cfg.gauss_dim
            dist_out_dim = 2 * cfg.gauss_dim  # 高斯分布需要 mean 和 raw_std 两部分

        # 完整潜状态特征维度 = 确定性记忆维度 + 随机状态维度
        self.feat_dim = cfg.deter_dim + self.stoch_dim
        norm = cfg.use_rmsnorm

        # 1. 观测编码器
        self.encoder = dreamer_mlp(cfg.obs_dim, cfg.hidden_dim, cfg.hidden_dim, layers=1, use_rmsnorm=norm)

        # 2. 确定性循环转移路径（GRU）
        self.pre_gru = nn.Sequential(
            nn.Linear(self.stoch_dim + cfg.act_dim, cfg.hidden_dim),
            RMSNorm(cfg.hidden_dim) if norm else nn.Identity(),
            nn.SiLU() if norm else nn.ELU(),
        )
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.deter_dim)

        # 3. 先验网络 p(z_t | h_t) 与 后验网络 q(z_t | h_t, emb_t)
        self.prior_net = dreamer_mlp(cfg.deter_dim, dist_out_dim, cfg.hidden_dim, layers=1, use_rmsnorm=norm)
        self.post_net = dreamer_mlp(cfg.deter_dim + cfg.hidden_dim, dist_out_dim, cfg.hidden_dim, layers=1, use_rmsnorm=norm)

        # 4. 观测解码器与奖励预测头（最后一层采用 DreamerV3 经典的零初始化 outscale=0）
        self.obs_decoder = dreamer_mlp(self.feat_dim, cfg.obs_dim, cfg.hidden_dim, layers=2, use_rmsnorm=norm)
        rew_out_dim = cfg.num_bins if cfg.use_symlog_twohot else 1
        self.rew_predictor = dreamer_mlp(self.feat_dim, rew_out_dim, cfg.hidden_dim, layers=2, use_rmsnorm=norm)
        nn.init.zeros_(self.rew_predictor[-1].weight)
        nn.init.zeros_(self.rew_predictor[-1].bias)
        self.rew_dist = TwoHotDist(cfg.num_bins, cfg.bin_low, cfg.bin_high)

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """初始化全零隐藏状态 (h_0, z_0)。"""
        h = torch.zeros(batch_size, self.deter_dim, device=device)
        z = torch.zeros(batch_size, self.stoch_dim, device=device)
        return h, z

    def get_feat(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """拼接确定性记忆 h_t 和随机潜状态 z_t，组成潜特征 s_t = [h_t, z_t]。"""
        return torch.cat([h, z], dim=-1)

    def _encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """若启用 Symlog，先对原始观测做 symlog 压缩再送入编码器。"""
        x = symlog(obs) if self.cfg.use_symlog_twohot else obs
        return self.encoder(x)

    def _decode_obs(self, feat: torch.Tensor) -> torch.Tensor:
        """解码输出真实物理空间的观测（若启用 Symlog，解码器输出处于 symlog 空间，需用 symexp 还原）。"""
        raw = self.obs_decoder(feat)
        return symexp(raw) if self.cfg.use_symlog_twohot else raw

    def predict_reward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        根据潜状态特征 feat 预测期望奖励（保持对 feat 可导！）。
        - Two-Hot 模式：通过 `softmax(logits) @ symexp(bins)` 计算可微期望奖励；
        - 消融 MSE 模式：直接输出标量预测值。
        """
        out = self.rew_predictor(feat)
        if self.cfg.use_symlog_twohot:
            return self.rew_dist.mean(out)
        return out

    # ---------- 离散 Unimix 分类分布辅助函数（DreamerV3 默认） ----------

    def _logits_to_unimix_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """
        将网络输出的扁平向量拆分成 (..., G, C) 形状，并施加 1% Unimix 均匀混合：
            probs = (1 - 0.01) * softmax(logits) + 0.01 * (1 / C)
        """
        shape = logits.shape[:-1] + (self.stoch_groups, self.stoch_classes)
        probs = F.softmax(logits.view(shape), dim=-1)
        u = self.cfg.unimix_ratio
        if u > 0.0:
            probs = (1.0 - u) * probs + u / float(self.stoch_classes)
        return probs

    def _sample_categorical_st(self, probs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        从离散分类分布采样，并应用直通梯度估计器（Straight-Through Estimator, STE）。
        【小白必看】：
        1. 前向传播时，我们采出真正的 0/1 离散 One-Hot 向量 `one_hot`（非 0 即 1）；
        2. 但 One-Hot 采样是阶跃函数，没有梯度！于是写一行黑魔法：
               `z = one_hot + probs - probs.detach()`
           数值上等于 `one_hot`（因为 `probs - probs.detach()` 在数值上为 0），
           但求导时 `one_hot` 和 `probs.detach()` 导数为 0，梯度全由 `probs` 顺畅传回神经网络！
        """
        if deterministic:
            idx = probs.argmax(dim=-1)
        else:
            # 使用向量化 Gumbel-Max 技巧替代 torch.distributions.Categorical，CPU 速度提升数倍
            u = torch.rand_like(probs).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            idx = (torch.log(probs + 1e-8) + gumbel).argmax(dim=-1)
        one_hot = F.one_hot(idx, num_classes=self.stoch_classes).to(probs.dtype)
        # Straight-Through 梯度透传，最后展平回 (..., stoch_groups * stoch_classes)
        z = one_hot + probs - probs.detach()
        return z.flatten(-2)

    # ---------- 连续高斯分布辅助函数（DreamerV2 对比 / 消融模式） ----------

    def _split_gauss(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        std = torch.clamp(F.softplus(raw_std) + 0.1, 0.1, 2.0)
        return mean, std

    def _sample_gauss(self, mean: torch.Tensor, std: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mean
        return mean + std * torch.randn_like(std)

    # ---------- 单步转移：先验想象（img_step）与后验滤波（obs_step） ----------

    def img_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单步想象/先验转移（闭眼推演）：仅靠 (prev_h, prev_z, prev_a) 预测下一步 (h, z, prior_param)。
        """
        x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
        h = self.gru(x, prev_h)
        prior_stats = self.prior_net(h)
        if self.cfg.use_categorical:
            prior_probs = self._logits_to_unimix_probs(prior_stats)
            z = self._sample_categorical_st(prior_probs, deterministic=deterministic)
            return h, z, prior_probs
        else:
            pm, ps = self._split_gauss(prior_stats)
            z = self._sample_gauss(pm, ps, deterministic=deterministic)
            return h, z, torch.cat([pm, ps], dim=-1)

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """供潜空间做梦调用的简化接口，仅返回下一步 (h, z)。"""
        h, z, _ = self.img_step(prev_h, prev_z, prev_a, deterministic=deterministic)
        return h, z

    def obs_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单步观测滤波/后验更新（睁眼修正）：结合新观测 obs 计算后验分布并采样 z。
        返回：(h, z, prior_param, post_param)。
        """
        emb = self._encode_obs(obs)
        x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
        h = self.gru(x, prev_h)

        prior_stats = self.prior_net(h)
        post_stats = self.post_net(torch.cat([h, emb], dim=-1))

        if self.cfg.use_categorical:
            prior_probs = self._logits_to_unimix_probs(prior_stats)
            post_probs = self._logits_to_unimix_probs(post_stats)
            z = self._sample_categorical_st(post_probs, deterministic=deterministic)
            return h, z, prior_probs, post_probs
        else:
            pm, ps = self._split_gauss(prior_stats)
            qm, qs = self._split_gauss(post_stats)
            z = self._sample_gauss(qm, qs, deterministic=deterministic)
            return h, z, torch.cat([pm, ps], dim=-1), torch.cat([qm, qs], dim=-1)

    def observe_sequence(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """沿时间维展开整批序列 (B, T, D)，收集各步的 h, z 及先验/后验分布参数。"""
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        h, z = self.init_state(B, device)

        hs, zs, priors, posts = [], [], [], []
        for t in range(T):
            prev_a = torch.zeros(B, self.cfg.act_dim, device=device) if t == 0 else act_seq[:, t - 1]
            h, z, p_param, q_param = self.obs_step(h, z, prev_a, obs_seq[:, t])
            hs.append(h)
            zs.append(z)
            priors.append(p_param)
            posts.append(q_param)

        return {
            "h": torch.stack(hs, dim=1),
            "z": torch.stack(zs, dim=1),
            "prior": torch.stack(priors, dim=1),
            "post": torch.stack(posts, dim=1),
        }

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
        """
        计算 DreamerV3 世界模型总损失（Nature 2025 Eq. 4）：
            L_WM = beta_pred * (w_o * L_obs + w_r * L_rew) + beta_dyn * L_dyn + beta_rep * L_rep
        """
        out = self.observe_sequence(obs_seq, act_seq)
        feats = self.get_feat(out["h"], out["z"])

        # 1. 观测重建损失（在 Symlog 空间或原始空间算 MSE）
        obs_pred_raw = self.obs_decoder(feats)
        obs_target = symlog(obs_seq) if self.cfg.use_symlog_twohot else obs_seq
        obs_loss = F.mse_loss(obs_pred_raw, obs_target, reduction="none").sum(dim=-1).mean()

        # 2. 奖励预测损失（Two-Hot 交叉熵损失，或消融时的普通 MSE）
        rew_out = self.rew_predictor(feats)
        if self.cfg.use_symlog_twohot:
            rew_loss = self.rew_dist.loss(rew_out, rew_seq).mean()
        else:
            rew_loss = F.mse_loss(rew_out, rew_seq, reduction="none").sum(dim=-1).mean()

        # 3. 动力学损失 L_dyn 与 表征损失 L_rep（跳过 t=0 冷启动步）
        p_param = out["prior"][:, 1:]
        q_param = out["post"][:, 1:]

        if self.cfg.use_categorical:
            # 离散分类 KL 散度：sum_{groups, classes} q * (log q - log p)
            def cat_kl(q_p: torch.Tensor, p_p: torch.Tensor) -> torch.Tensor:
                return (q_p * (torch.log(q_p + 1e-8) - torch.log(p_p + 1e-8))).sum(dim=(-1, -2))

            kl_dyn = cat_kl(q_param.detach(), p_param)
            kl_rep = cat_kl(q_param, p_param.detach())
        else:
            # 连续高斯 KL 散度（用于 DreamerV2 对比及架构消融）
            qm, qs = torch.chunk(q_param, 2, dim=-1)
            pm, ps = torch.chunk(p_param, 2, dim=-1)

            def gauss_kl(m1, s1, m2, s2):
                v1, v2 = s1.pow(2), s2.pow(2)
                return (torch.log(s2 / s1) + (v1 + (m1 - m2).pow(2)) / (2.0 * v2) - 0.5).sum(dim=-1)

            kl_dyn = gauss_kl(qm.detach(), qs.detach(), pm, ps)
            kl_rep = gauss_kl(qm, qs, pm.detach(), ps.detach())

        # Free Bits（自由比特）截断：若 KL 已经小于 free_bits (1.0 nat)，则不强行压低
        dyn_loss = torch.clamp(kl_dyn, min=self.cfg.free_bits).mean()
        rep_loss = torch.clamp(kl_rep, min=self.cfg.free_bits).mean()

        total_loss = (
            self.cfg.obs_weight * obs_loss
            + self.cfg.rew_weight * rew_loss
            + self.cfg.beta_dyn * dyn_loss
            + self.cfg.beta_rep * rep_loss
        )

        metrics = {
            "wm_loss": float(total_loss.item()),
            "obs_loss": float(obs_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "kl_loss": float(kl_dyn.mean().item()),
        }
        return total_loss, metrics, out


# 兼容别名
RSSMWorldModel = DreamerV3WorldModel


# ==============================================================================
# 第四部分：5%–95% 百分位回报归一化器 & Tanh 策略网络
# ==============================================================================


class ReturnNormalizer:
    """
    DreamerV3 (Nature 2025) 5%–95% 百分位 EMA 回报归一化器。

    【小白导读：为什么不用“均值方差标准化”，而要用“5%–95% 百分位差”？】
    如果一个批次里刚好有 1 条轨迹回报特别极端（异常值），传统标准差会被瞬间拉大；
    或者在简单任务后期所有轨迹回报几乎一样时，方差接近 0，除以方差会让梯度炸飞！
    DreamerV3 计算当前想象批次回报的 95% 分位数与 5% 分位数之差 `P95 - P5`，
    并用指数滑动平均（EMA, decay=0.99）平滑更新，再和 `1.0` 取最大值 `S = max(1, P95 - P5)`。
    这样除以 `S` 之后，无论环境奖励本身是 1 倍还是 100 倍，Actor 收到的优势信号尺度永远稳定在 O(1)！
    """

    def __init__(self, decay: float = 0.99, min_scale: float = 1.0):
        self.decay = decay
        self.min_scale = min_scale
        self.initialized = False
        self.ema_low = 0.0
        self.ema_high = 1.0

    @torch.no_grad()
    def update_and_get_scale(self, returns: torch.Tensor) -> float:
        flat = returns.reshape(-1)
        low = float(torch.quantile(flat, 0.05).item())
        high = float(torch.quantile(flat, 0.95).item())
        if not self.initialized:
            self.ema_low = low
            self.ema_high = high
            self.initialized = True
        else:
            self.ema_low = self.decay * self.ema_low + (1.0 - self.decay) * low
            self.ema_high = self.decay * self.ema_high + (1.0 - self.decay) * high
        return max(self.min_scale, self.ema_high - self.ema_low)


class TanhActor(nn.Module):
    """基于 Tanh 压缩高斯分布的连续动作策略网络（Actor），支持重参数化可微采样。"""

    def __init__(self, feat_dim: int, act_dim: int, hidden_dim: int, act_limit: float, use_rmsnorm: bool = True):
        super().__init__()
        self.net = dreamer_mlp(feat_dim, 2 * act_dim, hidden_dim, layers=2, use_rmsnorm=use_rmsnorm)
        self.act_limit = act_limit

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = torch.chunk(self.net(feat), 2, dim=-1)
        log_std = torch.clamp(log_std, -4.0, 1.0)
        std = torch.exp(log_std)
        return mean, std

    def sample(self, feat: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(feat)
        if deterministic:
            act = torch.tanh(mean) * self.act_limit
            return act, torch.zeros_like(act[:, :1])
        eps = torch.randn_like(std)
        pre_tanh = mean + std * eps
        y = torch.tanh(pre_tanh)
        act = y * self.act_limit
        # Tanh 变换后的对数概率密度（含雅可比修正项），取负号即近似策略熵
        log_prob = (
            -0.5 * (((pre_tanh - mean) / (std + 1e-6)).pow(2) + 2.0 * torch.log(std + 1e-6) + np.log(2.0 * np.pi))
            - torch.log(1.0 - y.pow(2) + 1e-6)
        ).sum(dim=-1, keepdim=True)
        entropy = -log_prob
        return act, entropy


# ==============================================================================
# 第五部分：完整 DreamerV3 智能体（世界模型学习 + 潜空间做梦 Actor-Critic）
# ==============================================================================


class DreamerV3Agent:
    """
    完整的 DreamerV3 (Nature 2025) 智能体。
    整合：
    - 离散 Unimix RSSM 世界模型（含 Symlog 观测编码/解码 + Two-Hot 奖励预测）
    - Two-Hot 分布回归 Critic + EMA 目标 Critic
    - 基于 5%–95% 百分位归一化与直通梯度想象的 Actor
    """

    def __init__(self, cfg: DreamerV3Config, seed: int = 0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cpu")

        self.wm = DreamerV3WorldModel(cfg).to(self.device)
        self.actor = TanhActor(
            self.wm.feat_dim, cfg.act_dim, cfg.hidden_dim, cfg.act_limit, use_rmsnorm=cfg.use_rmsnorm
        ).to(self.device)

        critic_out_dim = cfg.num_bins if cfg.use_symlog_twohot else 1
        self.critic = dreamer_mlp(
            self.wm.feat_dim, critic_out_dim, cfg.hidden_dim, layers=2, use_rmsnorm=cfg.use_rmsnorm
        ).to(self.device)
        # DreamerV3 经典零初始化（outscale=0），确保训练第 0 步价值预测严格为 0，避免初始归一化尺度虚高
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.critic_dist = TwoHotDist(cfg.num_bins, cfg.bin_low, cfg.bin_high).to(self.device)
        self.ret_norm = ReturnNormalizer(decay=0.99, min_scale=1.0)

        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.buffer = EpisodeReplayBuffer(cfg.obs_dim, cfg.act_dim)

    def _predict_value(self, net: nn.Module, feat: torch.Tensor) -> torch.Tensor:
        """从 Critic 或目标 Critic 网络输出真实空间期望价值。"""
        out = net(feat)
        if self.cfg.use_symlog_twohot:
            return self.critic_dist.mean(out)
        return out

    def _compute_lambda_returns(
        self, rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
    ) -> torch.Tensor:
        """
        反向递推计算 lambda-回报 V_lambda（形状 H, B, 1）。
        """
        H = rewards.shape[0]
        returns = torch.zeros_like(rewards)
        next_val = values[-1]
        for t in reversed(range(H)):
            next_val = rewards[t] + gamma * ((1.0 - lam) * values[t + 1] + lam * next_val)
            returns[t] = next_val
        return returns

    def pretrain_world_model(self, steps: int = 40) -> Dict[str, float]:
        """世界模型预热：用初始随机收集的轨迹先行训练世界模型。"""
        last_m: Dict[str, float] = {}
        for _ in range(steps):
            obs_seq, act_seq, rew_seq = self.buffer.sample_sequences(
                self.cfg.batch_size, self.cfg.seq_len, self.rng
            )
            wm_loss, last_m, _ = self.wm.compute_loss(
                obs_seq.to(self.device), act_seq.to(self.device), rew_seq.to(self.device)
            )
            self.wm_opt.zero_grad()
            wm_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
            self.wm_opt.step()
        return last_m

    def train_step(self) -> Dict[str, float]:
        """
        执行一次完整的 DreamerV3 训练步：
        1. 更新世界模型（Symlog 重建 + Two-Hot 奖励 + Free Bits 非对称 KL）
        2. 冻结世界模型与目标 Critic，在潜空间中向前想象 H 步，利用直通梯度更新 Actor
           （并用 5%-95% 百分位分位距归一化优势信号）
        3. 用 Two-Hot 交叉熵损失（或 MSE 消融）更新 Critic 并软更新目标 Critic
        """
        obs_seq, act_seq, rew_seq = self.buffer.sample_sequences(
            self.cfg.batch_size, self.cfg.seq_len, self.rng
        )
        obs_seq = obs_seq.to(self.device)
        act_seq = act_seq.to(self.device)
        rew_seq = rew_seq.to(self.device)

        # ==================== 1. 更新世界模型 ====================
        wm_loss, wm_metrics, post_out = self.wm.compute_loss(obs_seq, act_seq, rew_seq)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
        self.wm_opt.step()

        # ==================== 2. 潜空间想象更新 Actor ====================
        h_pool = post_out["h"][:, 4:-1].reshape(-1, self.cfg.deter_dim).detach()
        z_pool = post_out["z"][:, 4:-1].reshape(-1, self.wm.stoch_dim).detach()
        n_starts = min(self.cfg.imag_batch, h_pool.shape[0])
        discounts = (self.cfg.gamma ** torch.arange(self.cfg.horizon, dtype=torch.float32)).view(-1, 1, 1)

        actor_loss_val, critic_loss_val = 0.0, 0.0
        scale_val = 1.0
        for _ in range(self.cfg.ac_steps_per_wm):
            idx = torch.randperm(h_pool.shape[0])[:n_starts]
            h = h_pool[idx]
            z = z_pool[idx]

            # 冻结世界模型与目标 Critic，防止 Actor 篡改物理模拟器
            for p in self.wm.parameters():
                p.requires_grad_(False)
            for p in self.target_critic.parameters():
                p.requires_grad_(False)

            imag_feats = [self.wm.get_feat(h, z)]
            imag_entropies = []
            for _ in range(self.cfg.horizon):
                feat = imag_feats[-1]
                a, ent = self.actor.sample(feat, deterministic=False)
                h, z = self.wm.imagine_step(h, z, a, deterministic=False)
                imag_feats.append(self.wm.get_feat(h, z))
                imag_entropies.append(ent)

            imag_feats_t = torch.stack(imag_feats, dim=0)          # (H+1, N, feat_dim)
            imag_entropies_t = torch.stack(imag_entropies, dim=0)  # (H, N, 1)
            imag_rews = self.wm.predict_reward(imag_feats_t[1:])   # (H, N, 1)
            imag_vals_for_actor = self._predict_value(self.target_critic, imag_feats_t)

            lambda_rets = self._compute_lambda_returns(
                imag_rews, imag_vals_for_actor, self.cfg.gamma, self.cfg.lam
            )

            # DreamerV3 核心：用 5%-95% 百分位分位距归一化回报，实现奖励尺度不变性！
            if self.cfg.use_perc_norm:
                scale_val = self.ret_norm.update_and_get_scale(lambda_rets.detach())
                norm_rets = lambda_rets / scale_val
            else:
                norm_rets = lambda_rets

            actor_loss = -(discounts * (norm_rets + self.cfg.actor_entropy_scale * imag_entropies_t)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            self.actor_opt.step()

            for p in self.wm.parameters():
                p.requires_grad_(True)
            for p in self.target_critic.parameters():
                p.requires_grad_(True)

            # ==================== 3. 更新 Critic（Two-Hot 分布回归） ====================
            critic_out = self.critic(imag_feats_t[:-1].detach())
            critic_targets = lambda_rets.detach()
            if self.cfg.use_symlog_twohot:
                critic_loss = (discounts.squeeze(-1) * self.critic_dist.loss(critic_out, critic_targets)).mean()
            else:
                critic_loss = (discounts * F.mse_loss(critic_out, critic_targets, reduction="none")).mean()

            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
            self.critic_opt.step()

            # EMA 软更新目标 Critic
            with torch.no_grad():
                tau = self.cfg.target_tau
                for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

            actor_loss_val = float(actor_loss.item())
            critic_loss_val = float(critic_loss.item())

        wm_metrics["actor_loss"] = actor_loss_val
        wm_metrics["critic_loss"] = critic_loss_val
        wm_metrics["ret_scale"] = float(scale_val)
        return wm_metrics

    @torch.no_grad()
    def collect_episode(
        self, env, random_policy: bool = False, explore_noise: float = 0.25, eval_mode: bool = False
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        在真实环境中交互一个完整回合。
        注：在 `scale100` 模式下，`env.step` 返回给训练回放池的是放大 100 倍的 `rew`，
        而返回值 `ep_ret` 累加 `info["unscaled_reward"]`，用于与 MDP/POMDP 在同一物理尺度下公平打分！
        """
        obs = env.reset()
        h, z = self.wm.init_state(1, self.device)
        prev_a = torch.zeros(1, self.cfg.act_dim, device=self.device)

        obs_list, act_list, rew_list, unscaled_rew_list = [], [], [], []
        true_states = []
        ep_ret = 0.0

        for _ in range(env.max_episode_steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            h, z, _, _ = self.wm.obs_step(h, z, prev_a, obs_t, deterministic=eval_mode)
            feat = self.wm.get_feat(h, z)

            if random_policy:
                act = self.rng.uniform(-self.cfg.act_limit, self.cfg.act_limit, size=(self.cfg.act_dim,)).astype(np.float32)
            else:
                a_t, _ = self.actor.sample(feat, deterministic=eval_mode)
                act = a_t.squeeze(0).numpy().astype(np.float32)
                if not eval_mode and explore_noise > 0.0:
                    act = np.clip(
                        act + self.rng.normal(0.0, explore_noise, size=act.shape).astype(np.float32),
                        -self.cfg.act_limit,
                        self.cfg.act_limit,
                    )

            next_obs, rew, done, info = env.step(act)
            unscaled_r = float(info.get("unscaled_reward", rew))
            obs_list.append(obs)
            act_list.append(act)
            rew_list.append(rew)  # 存入回放池的是环境真实给的（可能是 100 倍放大的）奖励
            unscaled_rew_list.append(unscaled_r)
            true_states.append(info["true_state"])
            ep_ret += unscaled_r

            prev_a = torch.from_numpy(act).unsqueeze(0)
            obs = next_obs
            if done:
                break

        ep_data = {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "acts": np.asarray(act_list, dtype=np.float32),
            "rews": np.asarray(rew_list, dtype=np.float32),
            "unscaled_rews": np.asarray(unscaled_rew_list, dtype=np.float32),
            "true_states": np.asarray(true_states, dtype=np.float32),
        }
        if not eval_mode:
            self.buffer.add_episode(ep_data["obs"], ep_data["acts"], ep_data["rews"])
        return ep_ret, ep_data

    @torch.no_grad()
    def evaluate_open_loop_rollout(
        self,
        episodes: List[Dict[str, np.ndarray]],
        context_len: int = 10,
        rollout_steps: int = 30,
    ) -> Dict[str, object]:
        """
        开环 1~30 步想象精度评估：
        先看 `context_len` 步真实画面滤波热身，再“蒙眼”在先验空间连续推演 `rollout_steps` 步，
        统计每一步的观测重建 RMSE、以及前 15/30 步奖励预测决定系数 R^2 和 MAE。
        """
        obs_se_by_step = []
        rew_preds_all, rew_trues_all = [], []
        sample_true, sample_pred = None, None
        sample_rew_true, sample_rew_pred = None, None

        for ep_idx, ep in enumerate(episodes):
            obs = torch.from_numpy(ep["obs"]).unsqueeze(0)
            acts = torch.from_numpy(ep["acts"]).unsqueeze(0)
            # 统一使用真实尺度的奖励评估 R^2（若是 scale100，预测值也会除以 reward_mult 对比）
            rews_raw = ep["rews"]
            unscaled_rews = ep.get("unscaled_rews", rews_raw)
            mult = float(np.mean(np.abs(rews_raw) / (np.abs(unscaled_rews) + 1e-8))) if np.any(unscaled_rews != 0) else 1.0
            if mult < 2.0:
                mult = 1.0
            T = obs.shape[1]

            for start in range(0, T - context_len - rollout_steps, 40):
                h, z = self.wm.init_state(1, self.device)
                for t in range(context_len):
                    prev_a = torch.zeros(1, self.cfg.act_dim) if t == 0 else acts[:, start + t - 1]
                    h, z, _, _ = self.wm.obs_step(h, z, prev_a, obs[:, start + t], deterministic=True)

                pred_obs_seq = []
                pred_rew_seq = []
                true_obs_seq = ep["obs"][start + context_len : start + context_len + rollout_steps]
                true_rew_seq = unscaled_rews[start + context_len : start + context_len + rollout_steps]

                for k in range(rollout_steps):
                    prev_a = acts[:, start + context_len + k - 1]
                    h, z = self.wm.imagine_step(h, z, prev_a, deterministic=True)
                    feat = self.wm.get_feat(h, z)
                    o_hat = self.wm._decode_obs(feat).squeeze(0).numpy()
                    r_hat = float(self.wm.predict_reward(feat).item()) / mult
                    pred_obs_seq.append(o_hat)
                    pred_rew_seq.append(r_hat)

                pred_obs_arr = np.asarray(pred_obs_seq, dtype=np.float32)
                pred_rew_arr = np.asarray(pred_rew_seq, dtype=np.float32)

                se = np.mean((pred_obs_arr - true_obs_seq) ** 2, axis=-1)
                obs_se_by_step.append(se)
                rew_preds_all.append(pred_rew_arr)
                rew_trues_all.append(true_rew_seq)

                if sample_true is None and ep_idx == 0:
                    sample_true = true_obs_seq.copy()
                    sample_pred = pred_obs_arr.copy()
                    sample_rew_true = true_rew_seq.copy()
                    sample_rew_pred = pred_rew_arr.copy()

        mse_curve = np.mean(obs_se_by_step, axis=0)
        rmse_curve = np.sqrt(mse_curve)
        rp_arr = np.asarray(rew_preds_all)
        rt_arr = np.asarray(rew_trues_all)

        def calc_r2_mae(rt_sub, rp_sub):
            rt_f, rp_f = rt_sub.reshape(-1), rp_sub.reshape(-1)
            ss_res = np.sum((rt_f - rp_f) ** 2)
            ss_tot = np.sum((rt_f - np.mean(rt_f)) ** 2) + 1e-8
            return float(1.0 - ss_res / ss_tot), float(np.mean(np.abs(rt_f - rp_f)))

        rew_r2_15, rew_mae_15 = calc_r2_mae(rt_arr[:, :15], rp_arr[:, :15])
        rew_r2_30, rew_mae_30 = calc_r2_mae(rt_arr, rp_arr)

        return {
            "mse_curve": mse_curve.tolist(),
            "rmse_curve": rmse_curve.tolist(),
            "rew_r2": rew_r2_15,
            "rew_mae": rew_mae_15,
            "rew_r2_30": rew_r2_30,
            "rew_mae_30": rew_mae_30,
            "sample_true_obs": sample_true.tolist() if sample_true is not None else [],
            "sample_pred_obs": sample_pred.tolist() if sample_pred is not None else [],
            "sample_true_rew": sample_rew_true.tolist() if sample_rew_true is not None else [],
            "sample_pred_rew": sample_rew_pred.tolist() if sample_rew_pred is not None else [],
        }


# 兼容别名
DreamerRSSMAgent = DreamerV3Agent
