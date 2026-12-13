"""
Dreamer-RSSM 世界模型（Recurrent State-Space Model）完整 PyTorch 复现。

================================================================================
【小白必看：5 分钟搞懂什么是世界模型 & RSSM？】
================================================================================
1. 什么是“世界模型（World Model）”？
   普通强化学习（如 PPO、SAC，称为 Model-Free）就像闭着眼睛死记硬背：必须在真实
   环境里摔倒几万次，才知道“这个状态该往左推”。
   而“世界模型（Model-Based RL）”会先在脑海里建立一个**环境的内部物理模拟器**。
   一旦学会了这个模拟器，智能体就可以**不用接触真实环境，直接在脑海里“做梦/推演”**
   （比如：如果我现在往右用力，未来 15 步摆杆会怎么甩？能拿多少分？），从而用极少
   的真实交互样本就学会高超的控制技巧！

2. 什么是 RSSM（循环状态空间模型，Recurrent State-Space Model）？
   如果只用普通的循环神经网络（RNN/GRU），它是完全确定性的，遇到真实世界里的随机
   噪声或多种可能的未来时容易预测成“糊成一团的平均值”；
   如果只用纯随机隐变量模型（SSM/VAE），它没有长期记忆，在 POMDP（如隐藏速度）下
   记不住之前发生了什么。
   RSSM 的天才之处在于把大脑里的隐藏状态（Latent State）拆成**两半拼在一起**：
     - **确定性记忆路径 h_t**（由 GRU 维护）：像一本“连贯的物理笔记本”，负责记住
       长期历史信息（例如通过前几帧角度变化推算出隐藏的角速度）。
     - **随机隐状态 z_t**（服从高斯分布，采样得到）：像一个“不确定性胶囊”，负责捕捉
       环境的随机性、传感器噪声和多种可能的未来分支。
   把两者拼接成特征向量 s_t = [h_t, z_t]，就代表大脑对当前世界最完整的理解！

3. RSSM 里最重要的两个概念：“先验（Prior）” vs “后验（Posterior）”
   - **先验 p(z_t | h_t)** = **“闭眼猜”**：还没看到真实世界的新画面 o_t，仅凭过去记忆
     h_t 猜一猜当前状态 z_t 应该长什么样。—— 在“做梦（Imagination）”时只能用先验！
   - **后验 q(z_t | h_t, o_t)** = **“睁眼看并修正”**：已经看到了真实观测 o_t，结合
     记忆 h_t 推断出更准确的当前状态 z_t。—— 在“真实交互和训练世界模型”时用后验！
   - **训练目标**：让“闭眼猜的（先验）”尽可能接近“睁眼看到的（后验）”（用 KL 散度
     约束），同时要求拼接后的 [h_t, z_t] 能准确还原出观测 o_t 和奖励 r_t！

本文件具体实现内容：
- 循环状态空间模型（RSSM）及其两种架构消融变体：
    * 完整 RSSM (`rssm`)：确定性 GRU 记忆 h_t + 随机潜状态 z_t
    * 纯确定性消融 (`det`)：仅保留确定性 GRU 路径（去掉随机采样 z_t）
    * 纯随机消融 (`stoch`)：仅保留一阶马尔可夫随机转移（去掉循环记忆 h_t）
- DreamerV2 风格的 KL 平衡（KL Balancing，超参数 alpha）与自由比特（Free Nats）
- 潜空间想象 Actor-Critic（Latent Imagination）：基于 lambda-回报（V_lambda）、
  通过重参数化技巧把策略梯度直接穿过世界模型反向传播，并配合 EMA 目标评论家网络
- 开环 k 步推演评估指标（MSE、RMSE、奖励预测决定系数 R^2）
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RSSMConfig:
    """
    RSSM 世界模型与 Dreamer 智能体的全部超参数配置类。
    使用 @dataclass 可以方便地像结构体一样管理所有配置项并设置默认值。
    """

    # ---------- 环境接口维度 ----------
    obs_dim: int = 3          # 环境观测向量维度（MDP 为 3，POMDP 为 2）
    act_dim: int = 1          # 动作向量维度（倒立摆为 1 维力矩）
    act_limit: float = 2.0    # 动作幅值上限 [-2.0, +2.0]

    # ---------- 世界模型网络结构维度 ----------
    deter_dim: int = 48       # 确定性状态 h_t 的维度（GRU 隐藏层大小）
    stoch_dim: int = 12       # 随机隐状态 z_t 的维度（高斯分布维度）
    hidden_dim: int = 48      # 各个 MLP（编码器/解码器/先验/后验/Actor/Critic）的隐藏层宽度
    model_type: str = "rssm"  # 模型架构类型："rssm"（完整）| "det"（纯确定）| "stoch"（纯随机）

    # ---------- 世界模型损失函数权重 ----------
    kl_balance: float = 0.8   # KL 平衡系数 alpha：0.8 表示 80% 惩罚先验去追后验，20% 让后验靠拢先验
    kl_scale: float = 0.10    # 总损失中 KL 散度项的权重 beta
    obs_weight: float = 8.0   # 观测重建损失的权重 w_o
    rew_weight: float = 10.0  # 奖励预测损失的权重 w_r（奖励对学好策略极其关键，权重略高）
    free_nats: float = 0.1    # 自由比特阈值：当 KL 已经小于 0.1 时不再强行压低，避免后验坍塌

    # ---------- 潜空间想象（做梦）与强化学习超参数 ----------
    horizon: int = 15         # 想象步长 H：每次在脑海里向前连续推演多少步（默认 15 步）
    gamma: float = 0.99       # 折扣因子：未来奖励的重视程度（越接近 1 越看重长远利益）
    lam: float = 0.95         # lambda-回报系数：权衡短期真实预测与长期 Critic 估计的偏差-方差

    # ---------- 优化器与训练稳定性参数 ----------
    wm_lr: float = 1.5e-3             # 世界模型学习率
    actor_lr: float = 1.0e-3          # 策略网络（Actor）学习率
    critic_lr: float = 1.5e-3         # 价值网络（Critic）学习率
    actor_entropy_scale: float = 1.5e-3  # 策略熵正则系数 eta：鼓励动作保持一定随机性，防止过早陷入局部最优
    grad_clip: float = 10.0           # 梯度裁剪阈值，防止 RNN/长视野反向传播时梯度爆炸
    target_tau: float = 0.04          # 目标 Critic 网络的软更新系数（EMA 滑动平均速度）
    ac_steps_per_wm: int = 2          # 每更新 1 次世界模型，就在梦里更新几次 Actor-Critic

    # ---------- 采样批次参数 ----------
    batch_size: int = 20      # 训练世界模型时，每次采样多少条轨迹片段（B）
    seq_len: int = 20         # 每条轨迹片段的长度（T，连续多少个时间步）
    imag_batch: int = 40      # 每次做梦想象时，并行从多少个起点状态出发（N）
    reward_scale: float = 0.1 # 奖励缩放因子：把 Pendulum 原始奖励（约 [-16, 0]）缩放到 [-1.6, 0]，让网络更好拟合


class EpisodeReplayBuffer:
    """
    回合级经验回放池（Episode Replay Buffer）。

    【小白导读：为什么不用普通的单步回放池，而要按“整条回合”存？】
    普通的强化学习（如 SAC）只需要单步四元组 (s, a, r, s')；
    但世界模型 RSSM 里面有循环神经网络（GRU），训练时必须喂给它**连续的时间片段**
    （比如连续 20 步的观测、动作、奖励），它才能学会“时间上的因果演变和记忆”！
    因此这里把每个完整回合存成一个字典，采样时再随机切出长度为 seq_len 的连续小段。
    """

    def __init__(self, obs_dim: int, act_dim: int, max_episodes: int = 500):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_episodes = max_episodes  # 最多保存多少个回合，超出则丢弃最旧的（FIFO）
        self.episodes: List[Dict[str, np.ndarray]] = []

    def add_episode(
        self,
        obs: np.ndarray,
        acts: np.ndarray,
        rews: np.ndarray,
    ) -> None:
        """
        将一整条刚收集完的回合轨迹存入回放池。

        时间步对齐说明（非常重要！）：
        - obs 形状 (T, obs_dim)：第 t 步看到的观测 o_t
        - acts 形状 (T, act_dim)：在看到 o_t 之后执行的动作 a_t
        - rews 形状 (T,)：执行动作后获得的奖励 r_t
        在 RSSM 递推公式 h_t = f(h_{t-1}, z_{t-1}, a_{t-1}) -> 预测 o_t, r_t 中：
        第 t 步用到的动作是“上一步的动作 a_{t-1}”（t=0 时补全零向量），
        具体切片对齐逻辑在 `observe_sequence` 中处理。
        """
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)  # 队列满了就弹出最早的那一局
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
        """
        随机采样一批连续的时间序列片段，用于训练世界模型。

        返回值张量形状：
        - obs_b: (batch_size, seq_len, obs_dim)
        - act_b: (batch_size, seq_len, act_dim)
        - rew_b: (batch_size, seq_len, 1)
        """
        n_eps = len(self.episodes)
        obs_b = np.zeros((batch_size, seq_len, self.obs_dim), dtype=np.float32)
        act_b = np.zeros((batch_size, seq_len, self.act_dim), dtype=np.float32)
        rew_b = np.zeros((batch_size, seq_len, 1), dtype=np.float32)

        for i in range(batch_size):
            # 随机挑一局游戏
            ep = self.episodes[int(rng.integers(0, n_eps))]
            T = ep["obs"].shape[0]
            # 在这一局里随机挑一个合法的起始时间点 start，切出连续 seq_len 步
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


def mlp(in_dim: int, out_dim: int, hidden_dim: int, layers: int = 2) -> nn.Sequential:
    """
    快速构建多层感知机（MLP）的工具函数。
    使用 ELU 作为激活函数（Dreamer 系列论文的标准选择，比 ReLU 更平滑，
    在连续控制和世界模型梯度反传中表现更稳定）。
    最后一层不加激活函数，直接输出线性值。
    """
    mods: List[nn.Module] = []
    d = in_dim
    for _ in range(layers):
        mods.append(nn.Linear(d, hidden_dim))
        mods.append(nn.ELU())
        d = hidden_dim
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class RSSMWorldModel(nn.Module):
    """
    循环状态空间模型（Recurrent State-Space Model, RSSM）核心类。
    同时内置了用于论文消融实验的三种模式：
      - "rssm" : 完整版（确定性 GRU 记忆 h_t + 随机高斯潜状态 z_t）
      - "det"  : 纯确定性版（保留 GRU，但去掉随机采样和 KL 散度，类似普通 RNN 世界模型）
      - "stoch": 纯随机版（去掉 GRU 记忆 h_t，只靠上一步的 z_{t-1} 和 a_{t-1} 预测下一步，类似一阶马尔可夫 SSM）
    """

    def __init__(self, cfg: RSSMConfig):
        super().__init__()
        self.cfg = cfg
        self.model_type = cfg.model_type
        self.deter_dim = cfg.deter_dim
        self.stoch_dim = cfg.stoch_dim
        # 完整潜状态特征维度 = 确定性状态维度 + 随机状态维度，即 feat = [h_t, z_t]
        self.feat_dim = cfg.deter_dim + cfg.stoch_dim

        # 1. 观测编码器（Encoder）：把原始观测 o_t 压缩/映射到隐特征空间 emb_t
        # （如果是图像任务，这里通常是 CNN；倒立摆是低维向量，所以用 MLP 即可）
        self.encoder = mlp(cfg.obs_dim, cfg.hidden_dim, cfg.hidden_dim, layers=1)

        # 2. 确定性循环转移路径（Deterministic Path）：
        #    公式：h_t = GRU(MLP([z_{t-1}, a_{t-1}]), h_{t-1})
        #    先把上一步的随机状态 z_{t-1} 和动作 a_{t-1} 融合，再输入 GRUCell 更新长期记忆 h_t
        self.pre_gru = nn.Sequential(
            nn.Linear(cfg.stoch_dim + cfg.act_dim, cfg.hidden_dim),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.deter_dim)

        # 3. 先验网络（Prior Net）与后验网络（Posterior Net）：
        #    它们都输出 2 * stoch_dim 维，前一半是高斯分布的均值 mean，后一半是标准差参数 raw_std。
        #    - 完整 rssm / det：
        #        先验 p(z_t | h_t) 只看记忆 h_t（闭眼猜）
        #        后验 q(z_t | h_t, emb_t) 同时看记忆 h_t 和当前观测特征 emb_t（睁眼修正）
        #    - 纯随机 stoch 消融（无 h_t）：
        #        先验 p(z_t | z_{t-1}, a_{t-1}) 直接根据上一步状态和动作猜
        #        后验 q(z_t | z_{t-1}, a_{t-1}, emb_t) 结合当前观测特征修正
        if cfg.model_type == "stoch":
            self.prior_net = mlp(cfg.stoch_dim + cfg.act_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=2)
            self.post_net = mlp(cfg.stoch_dim + cfg.act_dim + cfg.hidden_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=2)
        else:
            self.prior_net = mlp(cfg.deter_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=1)
            self.post_net = mlp(cfg.deter_dim + cfg.hidden_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=1)

        # 4. 观测解码器（Decoder）与奖励预测器（Reward Predictor）：
        #    输入完整的潜状态特征 [h_t, z_t]，分别重建当前观测 o_hat 和预测当前奖励 r_hat。
        #    注：解码器只在训练世界模型和评估预测精度时用；在梦里训练策略时，其实只需要奖励预测器！
        self.obs_decoder = mlp(self.feat_dim, cfg.obs_dim, cfg.hidden_dim, layers=2)
        self.rew_predictor = mlp(self.feat_dim, 1, cfg.hidden_dim, layers=2)

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """在回合或序列开始时，初始化全零的隐藏状态 (h_0, z_0)。"""
        h = torch.zeros(batch_size, self.deter_dim, device=device)
        z = torch.zeros(batch_size, self.stoch_dim, device=device)
        return h, z

    def _split_dist(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将网络输出的 2*stoch_dim 维向量拆分为高斯分布的均值 mean 和标准差 std。
        - 用 softplus(raw_std) + 0.1 保证标准差严格大于 0.1（不会坍塌成 0 导致 KL 爆炸）
        - 用 clamp 限制在 [0.1, 2.0] 之间，防止分布方差失控
        """
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        std = F.softplus(raw_std) + 0.1
        std = torch.clamp(std, 0.1, 2.0)
        return mean, std

    def _sample(self, mean: torch.Tensor, std: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        从高斯分布 N(mean, std^2) 中采样随机隐状态 z_t。
        【小白必懂：重参数化技巧（Reparameterization Trick）】
        如果直接随机抽样，梯度无法反向传播；写成 `mean + std * 标准正态噪声` 后，
        随机性被剥离到外部噪声项里，梯度就可以顺畅地流回 mean 和 std 对应的神经网络！
        当 deterministic=True（如测试评估时），直接返回均值 mean，消除随机抖动。
        """
        if deterministic:
            return mean
        return mean + std * torch.randn_like(std)

    def get_feat(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """将确定性记忆 h_t 和随机潜状态 z_t 在最后一维拼接，得到完整的潜状态特征 s_t = [h_t, z_t]。"""
        return torch.cat([h, z], dim=-1)

    def img_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单步“想象/先验转移”（Imagination / Prior Step）。
        【通俗理解】：“闭着眼睛推演下一步”——完全不看环境的真实观测 o_t，
        仅根据上一步的 (prev_h, prev_z) 和刚做的动作 prev_a，预测下一步的 (h, z)。
        """
        if self.model_type == "rssm":
            # 1. 更新确定性记忆 h_t
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            # 2. 用先验网络从 h_t 猜出随机状态分布，并采样得到 z_t
            prior_mean, prior_std = self._split_dist(self.prior_net(h))
            z = self._sample(prior_mean, prior_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std

        elif self.model_type == "det":
            # 纯确定性 RNN（备用接口；实际消融想象走下方的 img_step_det_override）
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean = torch.zeros_like(prev_z)
            prior_std = torch.ones_like(prev_z)
            z = torch.zeros_like(prev_z)
            return h, z, prior_mean, prior_std

        elif self.model_type == "stoch":
            # 纯随机一阶马尔可夫 SSM：强行把循环记忆 h 置零，只靠 (prev_z, prev_a) 预测
            h = torch.zeros_like(prev_h)
            prior_mean, prior_std = self._split_dist(
                self.prior_net(torch.cat([prev_z, prev_a], dim=-1))
            )
            z = self._sample(prior_mean, prior_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def obs_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单步“观测滤波/后验更新”（Observation Filtering / Posterior Step）。
        【通俗理解】：“睁开眼睛看一眼真实画面 obs，然后修正大脑里的状态”。
        同时计算出：
          - 先验分布 (prior_mean, prior_std)：没看 obs 之前原本猜的
          - 后验分布 (post_mean, post_std)：看了 obs 之后修正的
        训练世界模型时，就是要缩小“先验”和“后验”之间的差距（KL 散度）！
        """
        # 先把原始观测 obs 编码成特征向量 emb
        emb = self.encoder(obs)

        if self.model_type == "rssm":
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean, prior_std = self._split_dist(self.prior_net(h))
            # 后验网络多接收了一个观测特征 emb，因此比先验更准确
            post_mean, post_std = self._split_dist(self.post_net(torch.cat([h, emb], dim=-1)))
            # 在观测步中，真实传递下去的状态 z 从更准确的后验分布中采样
            z = self._sample(post_mean, post_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std, post_mean, post_std

        elif self.model_type == "det":
            # 纯确定性 RNN 消融模式：
            # 为了公平对比，在看到真实观测 o_t 时，它依然需要把 o_t 吸收进状态里！
            # 因此用 post_net([h, emb]) 确定性地映射出 post_mean（不加采样噪声，不做随机分布），
            # 而在开环想象时用 prior_net(h) 确定性地预测下一步 z。
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean, _ = self._split_dist(self.prior_net(h))
            post_mean, _ = self._split_dist(self.post_net(torch.cat([h, emb], dim=-1)))
            prior_std = torch.ones_like(prior_mean)
            post_std = torch.ones_like(post_mean)
            # 确定性模式直接令 z = post_mean（零随机采样）
            return h, post_mean, prior_mean, prior_std, post_mean, post_std

        elif self.model_type == "stoch":
            # 纯随机一阶马尔可夫 SSM：没有循环记忆 h（恒为 0）
            h = torch.zeros_like(prev_h)
            inp = torch.cat([prev_z, prev_a], dim=-1)
            prior_mean, prior_std = self._split_dist(self.prior_net(inp))
            post_mean, post_std = self._split_dist(self.post_net(torch.cat([inp, emb], dim=-1)))
            z = self._sample(post_mean, post_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std, post_mean, post_std

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def img_step_det_override(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """专供 `det`（纯确定性）消融变体使用的单步想象函数：直接取 prior_mean，不加任何随机噪声。"""
        x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
        h = self.gru(x, prev_h)
        prior_mean, _ = self._split_dist(self.prior_net(h))
        return h, prior_mean, prior_mean, torch.ones_like(prior_mean)

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """统一的“向前想象一步”对外接口，自动根据 model_type 分发，仅返回新的 (h, z)。"""
        if self.model_type == "det":
            h, z, _, _ = self.img_step_det_override(prev_h, prev_z, prev_a)
            return h, z
        h, z, _, _ = self.img_step(prev_h, prev_z, prev_a, deterministic=deterministic)
        return h, z

    def observe_sequence(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        沿时间维度展开一整批真实轨迹序列（形状 (B, T, D)），逐步执行 obs_step。
        收集每一步的 h, z 以及先验/后验高斯分布参数，拼成时间序列张量返回。
        """
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        h, z = self.init_state(B, device)

        hs, zs = [], []
        prior_means, prior_stds = [], []
        post_means, post_stds = [], []

        for t in range(T):
            # 第 t 步推演需要的是“上一步执行的动作 a_{t-1}”；t=0 时没有上一步动作，用全零向量代替
            prev_a = torch.zeros(B, self.cfg.act_dim, device=device) if t == 0 else act_seq[:, t - 1]
            h, z, pm, ps, qm, qs = self.obs_step(h, z, prev_a, obs_seq[:, t])
            hs.append(h)
            zs.append(z)
            prior_means.append(pm)
            prior_stds.append(ps)
            post_means.append(qm)
            post_stds.append(qs)

        # 把长度为 T 的列表沿 dim=1 堆叠，还原成 (B, T, dim) 的张量
        return {
            "h": torch.stack(hs, dim=1),
            "z": torch.stack(zs, dim=1),
            "prior_mean": torch.stack(prior_means, dim=1),
            "prior_std": torch.stack(prior_stds, dim=1),
            "post_mean": torch.stack(post_means, dim=1),
            "post_std": torch.stack(post_stds, dim=1),
        }

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
        """
        计算世界模型的总训练损失（对应论文中的公式 (4) 和 (5)）。

        世界模型损失由三部分组成：
        1. 观测重建损失 (obs_loss)：检查潜状态 [h_t, z_t] 能不能把真实观测 o_t 准确还原出来；
        2. 奖励预测损失 (rew_loss)：检查潜状态 [h_t, z_t] 能不能把真实奖励 r_t 准确预测出来；
        3. KL 散度损失 (kl_loss)：强迫“闭眼猜的先验 p”和“睁眼看到的后验 q”保持一致！
        """
        # 1. 先在真实序列上跑一遍前向滤波，得到每一步的 h_t, z_t 和先验/后验分布
        out = self.observe_sequence(obs_seq, act_seq)
        feats = self.get_feat(out["h"], out["z"])  # (B, T, deter_dim + stoch_dim)

        # 2. 从潜状态特征解码观测、预测奖励
        obs_pred = self.obs_decoder(feats)
        rew_pred = self.rew_predictor(feats)

        # 计算观测和奖励的均方误差（MSE）：先在特征维求和，再对 batch 和时间步取平均
        obs_loss = F.mse_loss(obs_pred, obs_seq, reduction="none").sum(dim=-1).mean()
        rew_loss = F.mse_loss(rew_pred, rew_seq * self.cfg.reward_scale, reduction="none").sum(dim=-1).mean()

        if self.model_type == "det":
            # 纯确定性模式下没有概率分布，改用先验均值和后验均值的 MSE 作为动力学一致性损失
            # 注意切片 [:, 1:] 跳过 t=0，因为 t=0 是从全零状态冷启动的，先验无法预测初始状态
            # .detach() 截断后验梯度，让先验单向向后验靠拢
            kl_loss = F.mse_loss(out["prior_mean"][:, 1:], out["post_mean"][:, 1:].detach())
            raw_kl = kl_loss.item()
            total_loss = (
                self.cfg.obs_weight * obs_loss
                + self.cfg.rew_weight * rew_loss
                + 2.0 * kl_loss
            )
        else:
            # 跳过 t=0（冷启动步），只对 t=1..T-1 计算先验与后验之间的 KL 散度
            q_m, q_s = out["post_mean"][:, 1:], out["post_std"][:, 1:]
            p_m, p_s = out["prior_mean"][:, 1:], out["prior_std"][:, 1:]

            def gaussian_kl(m1, s1, m2, s2):
                """两个对角高斯分布 KL(N(m1, s1^2) || N(m2, s2^2)) 的解析闭式公式。"""
                var1, var2 = s1.pow(2), s2.pow(2)
                return (torch.log(s2 / s1) + (var1 + (m1 - m2).pow(2)) / (2.0 * var2) - 0.5).sum(dim=-1)

            # 【小白必懂：什么是 DreamerV2 的 KL Balancing（KL 平衡）？】
            # 普通 VAE 直接最小化 KL(q || p)，但这样有个大坑：因为“让后验 q 变傻去迎合先验 p”
            # 比“让先验 p 学会物理规律去追赶后验 q”容易得多，会导致表征退化！
            # KL Balancing 用 .detach()（stop-gradient，截断梯度）把 KL 拆成两项：
            #   - kl_dyn（动力学损失，权重 alpha=0.8）：固定后验 q，只更新先验 p，逼先验学会物理预测！
            #   - kl_rep（表征正则，权重 1-alpha=0.2）：固定先验 p，轻微正则化后验 q，让它别太难预测。
            alpha = self.cfg.kl_balance
            kl_dyn = gaussian_kl(q_m.detach(), q_s.detach(), p_m, p_s)
            kl_rep = gaussian_kl(q_m, q_s, p_m.detach(), p_s.detach())

            # Free Nats（自由比特）：用 clamp 截断下界，当 KL 已经小于 0.1 时梯度为 0，
            # 给随机状态 z_t 保留一点信息容量，防止它完全退化成无用的噪声。
            kl_dyn_clipped = torch.clamp(kl_dyn, min=self.cfg.free_nats).mean()
            kl_rep_clipped = torch.clamp(kl_rep, min=self.cfg.free_nats).mean()
            kl_loss = alpha * kl_dyn_clipped + (1.0 - alpha) * kl_rep_clipped
            raw_kl = kl_dyn.mean().item()
            total_loss = (
                self.cfg.obs_weight * obs_loss
                + self.cfg.rew_weight * rew_loss
                + self.cfg.kl_scale * kl_loss
            )

        metrics = {
            "wm_loss": float(total_loss.item()),
            "obs_loss": float(obs_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "kl_loss": float(raw_kl),
        }
        return total_loss, metrics, out


class TanhActor(nn.Module):
    """
    基于 Tanh 压缩高斯分布的连续动作策略网络（Actor）。

    【小白导读】：
    倒立摆的动作是连续数值且有物理上限 [-2.0, +2.0]。
    网络先输出无界高斯分布的均值 mean 和对数标准差 log_std，采样得到 pre_tanh，
    再用 tanh() 压到 (-1, 1) 之间，最后乘以 act_limit（2.0）就完美落在合法力矩范围内！
    """

    def __init__(self, feat_dim: int, act_dim: int, hidden_dim: int, act_limit: float):
        super().__init__()
        # 输出 2 * act_dim 维：一半是均值 mean，一半是对数标准差 log_std
        self.net = mlp(feat_dim, 2 * act_dim, hidden_dim, layers=2)
        self.act_limit = act_limit

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """根据输入的潜状态特征 feat，输出动作高斯分布的 (mean, std)。"""
        mean, log_std = torch.chunk(self.net(feat), 2, dim=-1)
        # 限制 log_std 范围，防止标准差过小（失去探索）或过大（动作乱跳）
        log_std = torch.clamp(log_std, -4.0, 1.0)
        std = torch.exp(log_std)
        return mean, std

    def sample(self, feat: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        采样一个可微分的连续动作，并同时计算该动作对应的近似策略熵（Entropy）。
        - deterministic=True：评估测试时直接取均值 tanh(mean)*limit，动作最稳；
        - deterministic=False：训练时用重参数化采样，让梯度能从奖励/价值一路传回策略网络。
        """
        mean, std = self.forward(feat)
        if deterministic:
            act = torch.tanh(mean) * self.act_limit
            return act, torch.zeros_like(act[:, :1])
        # 重参数化采样：pre_tanh = mean + std * eps
        eps = torch.randn_like(std)
        pre_tanh = mean + std * eps
        y = torch.tanh(pre_tanh)
        act = y * self.act_limit
        # 计算经过 tanh 变换后的对数概率密度 log_prob（包含雅可比行列式修正项 -log(1 - y^2)）
        # 策略熵 H = -E[log_prob]，单样本蒙特卡洛估计即 -log_prob
        log_prob = (
            -0.5 * (((pre_tanh - mean) / (std + 1e-6)).pow(2) + 2.0 * torch.log(std + 1e-6) + np.log(2.0 * np.pi))
            - torch.log(1.0 - y.pow(2) + 1e-6)
        ).sum(dim=-1, keepdim=True)
        entropy = -log_prob
        return act, entropy


class DreamerRSSMAgent:
    """
    完整的 Dreamer-RSSM 智能体：整合“世界模型学习”与“潜空间做梦 Actor-Critic”。

    【小白导读：这个类里一共有 3 个核心组件】
    1. `self.wm`（世界模型）：负责看懂环境、预测未来状态和奖励；
    2. `self.actor`（策略网络/演员）：看着大脑里的潜状态 [h_t, z_t] 决定该施加多大力矩；
    3. `self.critic`（价值网络/评论家）：评估当前潜状态 [h_t, z_t] 未来总共能拿多少分；
       另配一个慢速滑动平均的 `self.target_critic`（目标评论家），让价值估计更平稳不震荡。
    """

    def __init__(self, cfg: RSSMConfig, seed: int = 0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cpu")

        # 初始化世界模型、Actor、Critic 和目标 Critic
        self.wm = RSSMWorldModel(cfg).to(self.device)
        self.actor = TanhActor(self.wm.feat_dim, cfg.act_dim, cfg.hidden_dim, cfg.act_limit).to(self.device)
        self.critic = mlp(self.wm.feat_dim, 1, cfg.hidden_dim, layers=2).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)

        # 三个组件各自使用独立的 Adam 优化器
        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        # 回合级经验回放池
        self.buffer = EpisodeReplayBuffer(cfg.obs_dim, cfg.act_dim)

    def _compute_lambda_returns(
        self, rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
    ) -> torch.Tensor:
        """
        计算 Dreamer 论文核心的 lambda-回报（V_lambda，对应公式 (6)）。

        【小白导读：为什么不直接把想象的 15 步奖励加起来，而要算 lambda-回报？】
        因为在脑海里只想象 H=15 步，15 步之后的事情看不到，需要用 Critic 估计剩余价值；
        同时，每一步的 Critic 估计可能有偏差，而连加 15 步又可能有方差。
        V_lambda 从后往前递推，把“1步、2步、...、H步”的回报按指数权重 lambda 优雅地加权平均：
            V_lambda(t) = r_t + gamma * [ (1 - lam) * V(t+1) + lam * V_lambda(t+1) ]
        这样既降低了方差，又看得够远！

        参数形状：
            rewards: (H, B, 1)，想象出来的 H 步奖励 r_1 .. r_H
            values:  (H+1, B, 1)，目标 Critic 对状态 0 .. H 的价值估计
        返回：
            returns: (H, B, 1)，对应状态 0 .. H-1 的目标回报 V_lambda
        """
        H = rewards.shape[0]
        returns = torch.zeros_like(rewards)
        next_val = values[-1]  # 递推终点：第 H 步直接采用目标 Critic 的价值估计
        for t in reversed(range(H)):
            next_val = rewards[t] + gamma * ((1.0 - lam) * values[t + 1] + lam * next_val)
            returns[t] = next_val
        return returns

    def pretrain_world_model(self, steps: int = 40) -> Dict[str, float]:
        """
        世界模型预热（Warm-up）：
        在正式开始做梦训练 Actor-Critic 之前，先用随机收集的轨迹单独训练世界模型若干步，
        确保脑海里的“物理引擎”已经具备基本的预测能力。
        """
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
        执行一次完整的 Dreamer 训练步（包含三大步骤）：
        步骤 1：从回放池采样真实序列，更新世界模型（让模拟器更准）；
        步骤 2：从真实序列的后验状态出发，在脑海里向前“想象” H 步，直接反向传播梯度更新 Actor；
        步骤 3：用想象轨迹上的 lambda-回报作为标签，更新 Critic 和目标 Critic。
        """
        # 从回放池随机抽取一批连续轨迹片段 (B, T, D)
        obs_seq, act_seq, rew_seq = self.buffer.sample_sequences(
            self.cfg.batch_size, self.cfg.seq_len, self.rng
        )
        obs_seq = obs_seq.to(self.device)
        act_seq = act_seq.to(self.device)
        rew_seq = rew_seq.to(self.device)

        # ==================== 步骤 1：更新世界模型 ====================
        wm_loss, wm_metrics, post_out = self.wm.compute_loss(obs_seq, act_seq, rew_seq)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
        self.wm_opt.step()

        # ==================== 步骤 2：潜空间想象（做梦）更新 Actor ====================
        # 挑选“做梦的起点”：取刚算出来的后验状态 h, z。
        # 切片 [:, 4:-1] 跳过前 4 步冷启动（那时 GRU 记忆还没稳定）和最后一步，
        # 展平成一个起点池，并 .detach() 截断梯度（做梦不反向修改历史滤波过程）。
        h_pool = post_out["h"][:, 4:-1].reshape(-1, self.cfg.deter_dim).detach()
        z_pool = post_out["z"][:, 4:-1].reshape(-1, self.cfg.stoch_dim).detach()
        n_starts = min(self.cfg.imag_batch, h_pool.shape[0])
        # 时间步折扣权重 [1, gamma, gamma^2, ..., gamma^(H-1)]，形状 (H, 1, 1)
        discounts = (self.cfg.gamma ** torch.arange(self.cfg.horizon, dtype=torch.float32)).view(-1, 1, 1)

        actor_loss_val, critic_loss_val = 0.0, 0.0
        for _ in range(self.cfg.ac_steps_per_wm):
            # 从起点池中随机抽取 n_starts 个初始状态，并行开启 n_starts 场“梦境”
            idx = torch.randperm(h_pool.shape[0])[:n_starts]
            h = h_pool[idx]
            z = z_pool[idx]

            # 【关键细节】：冻结世界模型和目标 Critic 的参数梯度！
            # 我们希望梯度“穿过”世界模型传回给 Actor（告诉 Actor 怎么改动作能拿更高分），
            # 但绝对不能让 Actor 为了拿高分去篡改世界模型的物理规律（比如把模型改成无论干啥都给高分）！
            for p in self.wm.parameters():
                p.requires_grad_(False)
            for p in self.target_critic.parameters():
                p.requires_grad_(False)

            # 在潜空间里向前闭眼想象 H 步（全程不与真实环境交互！）
            imag_feats = [self.wm.get_feat(h, z)]
            imag_entropies = []
            for _ in range(self.cfg.horizon):
                feat = imag_feats[-1]
                # Actor 看着当前想象出的状态 feat，决定下一步动作 a（可微分重参数化采样）
                a, ent = self.actor.sample(feat, deterministic=False)
                # 世界模型根据 (h, z, a) 闭眼推演下一步潜状态 (h', z')
                h, z = self.wm.imagine_step(h, z, a, deterministic=False)
                imag_feats.append(self.wm.get_feat(h, z))
                imag_entropies.append(ent)

            # 堆叠整条梦境轨迹
            imag_feats_t = torch.stack(imag_feats, dim=0)         # 形状 (H+1, N, feat_dim)
            imag_entropies_t = torch.stack(imag_entropies, dim=0) # 形状 (H, N, 1)
            # 用世界模型的奖励预测器，给梦境中到达的每一步打分
            imag_rews = self.wm.rew_predictor(imag_feats_t[1:])   # 形状 (H, N, 1)
            # 用目标 Critic 估计梦境中每个状态的长期价值
            imag_vals_for_actor = self.target_critic(imag_feats_t)

            # 计算整条梦境的 lambda-回报（仍然保留着对 Actor 参数的计算图！）
            lambda_rets = self._compute_lambda_returns(
                imag_rews, imag_vals_for_actor, self.cfg.gamma, self.cfg.lam
            )
            # Actor 目标：最大化（折扣后的 lambda-回报 + 少量策略熵激励），取负号变成最小化损失
            actor_loss = -(discounts * (lambda_rets + self.cfg.actor_entropy_scale * imag_entropies_t)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            self.actor_opt.step()

            # 解冻世界模型和目标 Critic 的参数梯度，供下一轮训练使用
            for p in self.wm.parameters():
                p.requires_grad_(True)
            for p in self.target_critic.parameters():
                p.requires_grad_(True)

            # ==================== 步骤 3：在梦境轨迹上更新 Critic ====================
            # 用 .detach() 截断轨迹和目标回报的梯度，只做纯粹的监督回归（让 Critic 拟合 lambda_rets）
            pred_vals = self.critic(imag_feats_t[:-1].detach())
            critic_targets = lambda_rets.detach()
            critic_loss = (discounts * F.mse_loss(pred_vals, critic_targets, reduction="none")).mean()

            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
            self.critic_opt.step()

            # 指数滑动平均（EMA）软更新目标 Critic：target = (1 - tau) * target + tau * critic
            with torch.no_grad():
                tau = self.cfg.target_tau
                for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

            actor_loss_val = float(actor_loss.item())
            critic_loss_val = float(critic_loss.item())

        wm_metrics["actor_loss"] = actor_loss_val
        wm_metrics["critic_loss"] = critic_loss_val
        return wm_metrics

    @torch.no_grad()
    def collect_episode(
        self, env, random_policy: bool = False, explore_noise: float = 0.25, eval_mode: bool = False
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        在真实环境中运行一整个回合（收集训练数据，或进行无噪声性能评估）。

        【小白导读：智能体在真实环境里是怎么做决策的？】
        即使在 POMDP（看不到角速度）下，智能体也会实时运行世界模型的 `obs_step`：
        每看到一帧新观测 obs，就更新大脑里的记忆 (h, z)，再把拼好的特征 feat=[h, z]
        交给 Actor 决策！这就是为什么 RSSM 能在隐藏速度的情况下照样精准控杆。
        """
        obs = env.reset()
        h, z = self.wm.init_state(1, self.device)
        prev_a = torch.zeros(1, self.cfg.act_dim, device=self.device)

        obs_list, act_list, rew_list = [], [], []
        true_states = []
        ep_ret = 0.0

        for _ in range(env.max_episode_steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            # 实时后验滤波：融合新观测 obs_t 更新内部潜状态 (h, z)
            h, z, _, _, _, _ = self.wm.obs_step(h, z, prev_a, obs_t, deterministic=eval_mode)
            feat = self.wm.get_feat(h, z)

            if random_policy:
                # 随机探索阶段：在合法动作区间内均匀随机采样
                act = self.rng.uniform(-self.cfg.act_limit, self.cfg.act_limit, size=(self.cfg.act_dim,)).astype(np.float32)
            else:
                # 策略决策：根据内部潜状态 feat 输出动作
                a_t, _ = self.actor.sample(feat, deterministic=eval_mode)
                act = a_t.squeeze(0).numpy().astype(np.float32)
                # 训练收集数据时叠加高斯探索噪声，帮助发现更好的动作轨迹
                if not eval_mode and explore_noise > 0.0:
                    act = np.clip(
                        act + self.rng.normal(0.0, explore_noise, size=act.shape).astype(np.float32),
                        -self.cfg.act_limit,
                        self.cfg.act_limit,
                    )

            # 与真实物理环境交互一步
            next_obs, rew, done, info = env.step(act)
            obs_list.append(obs)
            act_list.append(act)
            rew_list.append(rew)
            true_states.append(info["true_state"])
            ep_ret += rew

            # 记录当前动作作为下一步的 prev_a，推进观测
            prev_a = torch.from_numpy(act).unsqueeze(0)
            obs = next_obs
            if done:
                break

        # 奖励对齐说明：
        # 在 Pendulum-v1 中，单步奖励 r_t = -(theta_t^2 + 0.1*theta_dot_t^2 + 0.001*a_t^2)，
        # 主要取决于当前状态 obs_t，因此将 r_t 与 obs_t 保存在同一时间下标 t 上，
        # 让 rew_predictor(h_t, z_t) 直接预测 r_t。
        ep_data = {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "acts": np.asarray(act_list, dtype=np.float32),
            "rews": np.asarray(rew_list, dtype=np.float32),
            "true_states": np.asarray(true_states, dtype=np.float32),
        }
        # 只有在非评估模式下才存入回放池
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
        开环多步想象预测精度评估（Open-loop k-step Rollout Evaluation）。

        【小白导读：什么是“开环推演”？为什么它是检验世界模型好坏的照妖镜？】
        所谓“开环（Open-loop）”，就是：
        1. 先给世界模型看 `context_len`（如 10）步真实观测画面，让它“热身”摸清当前摆杆
           在哪里、转多快（上下文滤波阶段）；
        2. 接着**彻底蒙上它的眼睛**（不再给任何真实观测），只告诉它接下来 `rollout_steps`
           （如 30）步每一步施加的真实动作，让它纯靠自己的先验动力学一步步向后推演，
           并用解码器还原出它想象的观测 o_hat 和奖励 r_hat；
        3. 把它想象的 30 步结果和真实物理轨迹逐帧对比，计算：
           - 每一步的 MSE / RMSE（看误差是否随步数 k 滚雪球式发散，即复合误差 Compounding Error）
           - 奖励预测的决定系数 R^2（越接近 1 说明对奖励预测越准）和平均绝对误差 MAE。
        """
        obs_se_by_step = []
        rew_preds_all, rew_trues_all = [], []
        sample_true, sample_pred = None, None
        sample_rew_true, sample_rew_pred = None, None

        for ep_idx, ep in enumerate(episodes):
            obs = torch.from_numpy(ep["obs"]).unsqueeze(0)  # (1, T, D)
            acts = torch.from_numpy(ep["acts"]).unsqueeze(0)
            rews = ep["rews"]
            T = obs.shape[1]
            # 在每条 200 步的轨迹上，每隔 40 步取一个不重叠的测试窗口，使评测更充分
            for start in range(0, T - context_len - rollout_steps, 40):
                h, z = self.wm.init_state(1, self.device)

                # ---------- 阶段 A：上下文滤波（睁眼看前 context_len 步） ----------
                for t in range(context_len):
                    prev_a = torch.zeros(1, self.cfg.act_dim) if t == 0 else acts[:, start + t - 1]
                    h, z, _, _, _, _ = self.wm.obs_step(h, z, prev_a, obs[:, start + t], deterministic=True)

                # ---------- 阶段 B：开环想象（蒙眼连续预测 rollout_steps 步） ----------
                pred_obs_seq = []
                pred_rew_seq = []
                true_obs_seq = ep["obs"][start + context_len : start + context_len + rollout_steps]
                true_rew_seq = rews[start + context_len : start + context_len + rollout_steps]

                for k in range(rollout_steps):
                    prev_a = acts[:, start + context_len + k - 1]
                    # 纯先验推演一步，绝对不传入真实观测！
                    h, z = self.wm.imagine_step(h, z, prev_a, deterministic=True)
                    feat = self.wm.get_feat(h, z)
                    # 把脑海里的潜状态解码回观测空间和奖励空间（注意奖励要除以 reward_scale 还原回真实量纲）
                    o_hat = self.wm.obs_decoder(feat).squeeze(0).numpy()
                    r_hat = float(self.wm.rew_predictor(feat).item()) / self.cfg.reward_scale
                    pred_obs_seq.append(o_hat)
                    pred_rew_seq.append(r_hat)

                pred_obs_arr = np.asarray(pred_obs_seq, dtype=np.float32)
                pred_rew_arr = np.asarray(pred_rew_seq, dtype=np.float32)

                # 计算每一步 k=1..rollout_steps 的观测均方误差，形状 (rollout_steps,)
                se = np.mean((pred_obs_arr - true_obs_seq) ** 2, axis=-1)
                obs_se_by_step.append(se)
                rew_preds_all.append(pred_rew_arr)
                rew_trues_all.append(true_rew_seq)

                # 保存第一条测试窗口的预测轨迹与真实轨迹，供后续画可视化对比图（图 8）
                if sample_true is None and ep_idx == 0:
                    sample_true = true_obs_seq.copy()
                    sample_pred = pred_obs_arr.copy()
                    sample_rew_true = true_rew_seq.copy()
                    sample_rew_pred = pred_rew_arr.copy()

        # 跨所有测试窗口取平均，得到误差随预测步长 k 变化的曲线
        mse_curve = np.mean(obs_se_by_step, axis=0)
        rmse_curve = np.sqrt(mse_curve)
        rp_arr = np.asarray(rew_preds_all)  # (窗口数, rollout_steps)
        rt_arr = np.asarray(rew_trues_all)

        def calc_r2_mae(rt_sub, rp_sub):
            """计算决定系数 R^2（公式 10）与平均绝对误差 MAE。"""
            rt_f, rp_f = rt_sub.reshape(-1), rp_sub.reshape(-1)
            ss_res = np.sum((rt_f - rp_f) ** 2)
            ss_tot = np.sum((rt_f - np.mean(rt_f)) ** 2) + 1e-8
            return float(1.0 - ss_res / ss_tot), float(np.mean(np.abs(rt_f - rp_f)))

        # 分别统计前 15 步（对应想象视野 H=15）和全部 30 步的奖励预测精度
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
