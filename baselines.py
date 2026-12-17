"""
用于与 DreamerV3 (Nature 2025) 世界模型进行横向对比的经典基线算法（Baselines）。

================================================================================
【小白导读：为什么要对比这些基线？它们在 Scale-100x 和 POMDP 下会遇到什么瓶颈？】
================================================================================
为了全面验证 DreamerV3 的三大优势（样本效率、POMDP 循环记忆、奖励尺度不变性），
论文除了在 `run_experiments.py` 中直接对比前代 DreamerV2（连续高斯 + MSE + 无百分位归一化）外，
本文件还实现了以下三大经典强化学习基线：

1. SAC（Soft Actor-Critic，柔性演员-评论家）：
   - 无模型离策略最强代表。在普通 MDP 下表现不错，但缺乏循环记忆（POMDP 吃亏），
     且固定温度系数 alpha=0.2 与固定 reward_scale=0.1 在 100 倍奖励尺度下会严重失衡。
2. PPO（Proximal Policy Optimization，近端策略优化）：
   - 无模型在线策略代表。需要大量交互样本，11,000 步预算下往往学不充分；
     且同样缺乏对隐状态（隐藏角速度）的记忆能力。
3. MLP-MBRL（单步前馈世界模型 + 观测空间想象 Actor-Critic）：
   - 有模型基线，但没有循环记忆 h_t、没有离散分类状态、也没有 Symlog/Two-Hot 分布回归，
     在 POMDP 和 Scale-100x 下都会出现显著的误差放大与训练不稳定。

注意：所有基线在训练时接收环境真实返回的奖励（含 Scale-100x 下放大 100 倍的奖励），
而在计算评测得分时统一累加 `info["unscaled_reward"]`，保证跨基准评分尺度完全一致！
"""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rssm import TanhActor, mlp


class TransitionBuffer:
    """
    单步转移经验回放池（Transition Replay Buffer），供 SAC 和 MLP-MBRL 使用。

    【与 RSSM 的 EpisodeReplayBuffer 的区别】：
    SAC 和 MLP-MBRL 都是“一阶马尔可夫”算法（只看当前一步，不看历史序列），
    所以只需要把每一步拆成独立的五元组 (o, a, r, o2, done) 存进循环数组即可，
    采样时随机抽一批独立的单步转移。
    """

    def __init__(self, obs_dim: int, act_dim: int, max_size: int = 50000):
        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)       # 当前观测 o_t
        self.acts = np.zeros((max_size, act_dim), dtype=np.float32)      # 执行动作 a_t
        self.rews = np.zeros((max_size, 1), dtype=np.float32)            # 获得奖励 r_t
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)  # 下一观测 o_{t+1}
        self.dones = np.zeros((max_size, 1), dtype=np.float32)           # 是否终止标志
        self.max_size = max_size
        self.ptr = 0   # 环形队列写入指针
        self.size = 0  # 当前已存数据条数

    def add(self, o, a, r, o2, d):
        """写入一条单步交互经验，满了之后从头循环覆盖最旧的数据。"""
        self.obs[self.ptr] = o
        self.acts[self.ptr] = a
        self.rews[self.ptr] = r
        self.next_obs[self.ptr] = o2
        self.dones[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, rng: np.random.Generator):
        """随机均匀抽取 batch_size 条单步转移，转成 PyTorch 张量返回。"""
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.acts[idx]),
            torch.from_numpy(self.rews[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )


class SACAgent:
    """
    标准 Soft Actor-Critic (Haarnoja et al., 2018) 算法实现，带双 Q 网络（Twin Q-Networks）。

    【核心思想】：
    1. 最大熵强化学习：不仅想拿高分，还希望动作分布尽量随机（探索性强，不易卡死）；
       目标里多了一项 `-alpha * logp`（即 +alpha * 熵）。
    2. 双 Q 网络（q1, q2）取最小值：防止 Q 网络盲目乐观（高估价值），大幅提升训练稳定性。
    3. 离线策略（Off-Policy）：历史回放池里的数据可以反复抽取训练，样本利用率比 PPO 高得多。
    """

    def __init__(self, obs_dim: int, act_dim: int, act_limit: float = 2.0, hidden_dim: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self.act_limit = act_limit
        self.gamma = 0.99   # 折扣因子
        self.tau = 0.005    # 目标 Q 网络的软更新速率（Polyak 平均）
        self.alpha = 0.2    # 熵温度系数：控制“追求探索随机性”的权重

        # 策略网络（Actor）：直接输入原始观测 obs_dim（关闭 RMSNorm 以匹配标准 SAC）
        self.actor = TanhActor(obs_dim, act_dim, hidden_dim, act_limit, use_rmsnorm=False)
        # 双评论家网络（Twin Q）：输入 [obs, act]，输出 Q(s, a) 价值
        self.q1 = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        # 对应的两个目标 Q 网络，用于稳定计算 TD 目标
        self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=1e-3)
        self.buffer = TransitionBuffer(obs_dim, act_dim)

    def _sample_with_logp(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """重参数化采样 Tanh 压缩动作，并返回精确的对数概率 logp（含 tanh 雅可比修正）。"""
        mean, std = self.actor(obs)
        eps = torch.randn_like(std)
        pre = mean + std * eps
        y = torch.tanh(pre)
        act = y * self.act_limit
        logp = (
            -0.5 * (((pre - mean) / (std + 1e-6)).pow(2) + 2.0 * torch.log(std + 1e-6) + np.log(2.0 * np.pi))
            - torch.log(1.0 - y.pow(2) + 1e-6)
        ).sum(dim=-1, keepdim=True)
        return act, logp

    def train_step(self, batch_size: int = 64) -> None:
        """执行一次 SAC 的 Q 网络更新、Actor 策略更新与目标网络软更新。"""
        if self.buffer.size < batch_size:
            return
        o, a, r, o2, d = self.buffer.sample(batch_size, self.rng)
        # 与 RSSM 保持一致的奖励缩放（0.1），保证梯度尺度公平
        r_scaled = r * 0.1

        # 1. 计算软贝尔曼目标（Soft Bellman Target）：y = r + gamma * (min(Q1', Q2') - alpha * logp')
        with torch.no_grad():
            a2, logp2 = self._sample_with_logp(o2)
            q_next = torch.min(self.q1_t(torch.cat([o2, a2], -1)), self.q2_t(torch.cat([o2, a2], -1)))
            target = r_scaled + self.gamma * (1.0 - d) * (q_next - self.alpha * logp2)

        # 2. 更新双 Q 网络（最小化均方误差）
        q1_val = self.q1(torch.cat([o, a], -1))
        q2_val = self.q2(torch.cat([o, a], -1))
        q_loss = F.mse_loss(q1_val, target) + F.mse_loss(q2_val, target)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        # 3. 更新策略网络 Actor：最大化 Q(o, a_new) - alpha * logp_new（即最小化相反数）
        a_new, logp_new = self._sample_with_logp(o)
        q_new = torch.min(self.q1(torch.cat([o, a_new], -1)), self.q2(torch.cat([o, a_new], -1)))
        actor_loss = (self.alpha * logp_new - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # 4. 滑动平均软更新目标 Q 网络
        with torch.no_grad():
            for tp, p in zip(self.q1_t.parameters(), self.q1.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            for tp, p in zip(self.q2_t.parameters(), self.q2.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """根据单帧观测输出动作（eval_mode 下 deterministic=True 取确定性均值）。"""
        o_t = torch.from_numpy(obs).unsqueeze(0)
        a_t, _ = self.actor.sample(o_t, deterministic=deterministic)
        return a_t.squeeze(0).numpy().astype(np.float32)

    def collect_episode(self, env, random_policy: bool = False, updates_per_step: int = 1, eval_mode: bool = False) -> float:
        """运行一个回合；训练模式下边交互边将经验存入回放池，并每隔 2 步更新一次网络。"""
        obs = env.reset()
        ep_ret = 0.0
        for step_i in range(env.max_episode_steps):
            if random_policy:
                act = self.rng.uniform(-self.act_limit, self.act_limit, size=(self.act_dim,)).astype(np.float32)
            else:
                act = self.act(obs, deterministic=eval_mode)
            next_obs, rew, done, info = env.step(act)
            ep_ret += float(info.get("unscaled_reward", rew))
            if not eval_mode:
                # Pendulum-v1 只是时间步满 200 截断而非真正“死亡”，所以终端标志传 False 以正确引导价值
                self.buffer.add(obs, act, rew, next_obs, False)
                if not random_policy and (step_i % 2 == 0):
                    for _ in range(updates_per_step):
                        self.train_step(batch_size=64)
            obs = next_obs
            if done:
                break
        return ep_ret


class PPOAgent:
    """
    近端策略优化算法（Proximal Policy Optimization, Schulman et al., 2017），配合 GAE 优势估计。

    【核心思想】：
    1. 在线策略（On-Policy）：用当前策略去环境里跑几局收集一批轨迹，专门用来更新当前策略，
       更新完后这批数据就作废，下一轮重新收集。
    2. GAE（广义优势估计）：计算每个动作比“平均水平”好多少（Advantage），降低策略梯度方差。
    3. Clip 裁剪：限制新旧策略的概率比值 ratio 在 [1-eps, 1+eps] 内，防止一步迈太大把策略更新崩。
    """

    def __init__(self, obs_dim: int, act_dim: int, act_limit: float = 2.0, hidden_dim: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self.act_limit = act_limit
        self.gamma = 0.99    # 折扣因子
        self.lam = 0.95      # GAE 的 lambda 衰减系数
        self.clip_eps = 0.2  # PPO 截断范围 [0.8, 1.2]

        # 策略均值网络 + 可学习的全局动作对数标准差 + 状态价值网络 V(s)
        self.policy_mean = mlp(obs_dim, act_dim, hidden_dim, layers=2)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.value_net = mlp(obs_dim, 1, hidden_dim, layers=2)

        self.opt = torch.optim.Adam(
            list(self.policy_mean.parameters()) + [self.log_std] + list(self.value_net.parameters()),
            lr=3e-3,
        )

    def _dist(self, obs: torch.Tensor):
        """构造当前观测对应的高斯动作分布 Normal(mean, std)。"""
        mean = torch.tanh(self.policy_mean(obs)) * self.act_limit
        std = torch.exp(torch.clamp(self.log_std, -3.0, 1.0)).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    @torch.no_grad()
    def evaluate(self, env, n_episodes: int = 5) -> float:
        """无噪声确定性评估 PPO 策略在 n_episodes 个回合上的平均得分。"""
        rets = []
        for _ in range(n_episodes):
            obs = env.reset()
            ep_ret = 0.0
            for _ in range(env.max_episode_steps):
                mean = torch.tanh(self.policy_mean(torch.from_numpy(obs).unsqueeze(0))) * self.act_limit
                act = np.clip(mean.squeeze(0).numpy(), -self.act_limit, self.act_limit)
                obs, rew, done, info = env.step(act)
                ep_ret += float(info.get("unscaled_reward", rew))
                if done:
                    break
            rets.append(ep_ret)
        return float(np.mean(rets))

    def collect_and_update(self, env, episodes_per_update: int = 5) -> float:
        """
        PPO 完整的一轮迭代：
        1. 用当前策略在环境里收集 episodes_per_update 个回合（共 5*200=1000 步）；
        2. 反向递推计算每一步的 GAE 优势函数 adv 和目标回报 ret；
        3. 在这批数据上分 mini-batch 重复优化 10 个 epoch。
        """
        obs_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], []
        ep_rets = []

        # ---------- 阶段 1：采样收集轨迹 ----------
        for _ in range(episodes_per_update):
            obs = env.reset()
            e_obs, e_act, e_logp, e_rew, e_val = [], [], [], [], []
            ep_ret = 0.0
            for _ in range(env.max_episode_steps):
                o_t = torch.from_numpy(obs).unsqueeze(0)
                with torch.no_grad():
                    dist = self._dist(o_t)
                    a_raw = dist.sample()
                    logp = dist.log_prob(a_raw).sum(-1)
                    val = self.value_net(o_t).squeeze(-1)
                act_exec = np.clip(a_raw.squeeze(0).numpy(), -self.act_limit, self.act_limit)
                next_obs, rew, done, info = env.step(act_exec)
                e_obs.append(obs)
                e_act.append(a_raw.squeeze(0).numpy())
                e_logp.append(logp.item())
                e_rew.append(rew * 0.1)  # 固定缩放系数（在 scale100 下会放大 100 倍）
                e_val.append(val.item())
                ep_ret += float(info.get("unscaled_reward", rew))
                obs = next_obs
                if done:
                    break
            ep_rets.append(ep_ret)

            # ---------- 阶段 2：计算 GAE 优势与目标回报 ----------
            with torch.no_grad():
                last_v = self.value_net(torch.from_numpy(obs).unsqueeze(0)).item()
            e_val.append(last_v)
            gae = 0.0
            e_adv = np.zeros(len(e_rew), dtype=np.float32)
            for t in reversed(range(len(e_rew))):
                # TD 误差 delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
                delta = e_rew[t] + self.gamma * e_val[t + 1] - e_val[t]
                gae = delta + self.gamma * self.lam * gae
                e_adv[t] = gae
            # 目标回报 = 优势 + 当前状态价值估计
            e_ret = e_adv + np.asarray(e_val[:-1], dtype=np.float32)

            obs_buf.extend(e_obs)
            act_buf.extend(e_act)
            logp_buf.extend(e_logp)
            ret_buf.extend(e_ret.tolist())
            adv_buf.extend(e_adv.tolist())

        # 将整个批次转为张量，并对优势值做标准化（均值为 0、标准差为 1）以稳定梯度
        obs_t = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32))
        act_t = torch.from_numpy(np.asarray(act_buf, dtype=np.float32))
        old_logp_t = torch.from_numpy(np.asarray(logp_buf, dtype=np.float32))
        ret_t = torch.from_numpy(np.asarray(ret_buf, dtype=np.float32))
        adv_t = torch.from_numpy(np.asarray(adv_buf, dtype=np.float32))
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # ---------- 阶段 3：PPO-Clip 多轮小批量更新 ----------
        N = obs_t.shape[0]
        batch_size = 128
        for _ in range(10):
            perm = torch.randperm(N)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                dist = self._dist(obs_t[idx])
                logp = dist.log_prob(act_t[idx]).sum(-1)
                # 重要性采样比率 ratio = pi_new(a|s) / pi_old(a|s)
                ratio = torch.exp(logp - old_logp_t[idx])
                s1 = ratio * adv_t[idx]
                s2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                # 策略裁剪损失 + 价值函数回归损失 - 熵探索奖励
                policy_loss = -torch.min(s1, s2).mean()
                val_loss = F.mse_loss(self.value_net(obs_t[idx]).squeeze(-1), ret_t[idx])
                ent = dist.entropy().sum(-1).mean()
                loss = policy_loss + 0.5 * val_loss - 0.01 * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy_mean.parameters()) + [self.log_std] + list(self.value_net.parameters()),
                    0.5,
                )
                self.opt.step()

        return float(np.mean(ep_rets))


class FeedforwardMBRLAgent:
    """
    单步前馈马尔可夫世界模型 + 观测空间想象 Actor-Critic（论文中的 MLP-MBRL 基线）。

    【与 Dreamer-RSSM 的精准对照】：
    它同样采用“学一个世界模型 -> 在脑海里想象 H 步 -> 反向传播训练 Actor-Critic”的范式，
    但世界模型被简化成最基础的残差全连接网络：
        o_{t+1} = o_t + dyn_net(o_t, a_t)
        r_t     = rew_net(o_t, a_t)
    既没有 GRU 确定性记忆 h_t，也没有随机潜状态 z_t！
    因此它在全观测 MDP 上能学得不错，但在 POMDP（隐藏速度 + 含噪）下会出现严重的模型失配。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        act_limit: float = 2.0,
        hidden_dim: int = 64,
        horizon: int = 15,
        seed: int = 0,
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.act_limit = act_limit
        self.horizon = horizon
        self.gamma = 0.99
        self.lam = 0.95
        self.reward_scale = 0.1

        # 动力学网络：预测状态变化量 delta_o = o_{t+1} - o_t（残差预测比直接预测 o_{t+1} 更准）
        self.dyn_net = mlp(obs_dim + act_dim, obs_dim, hidden_dim, layers=2)
        # 奖励网络：预测单步缩放奖励
        self.rew_net = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        # Actor 和 Critic 直接工作在原始观测空间 obs_dim 上
        self.actor = TanhActor(obs_dim, act_dim, hidden_dim, act_limit, use_rmsnorm=False)
        self.critic = mlp(obs_dim, 1, hidden_dim, layers=2)
        self.target_critic = copy.deepcopy(self.critic)

        self.wm_opt = torch.optim.Adam(list(self.dyn_net.parameters()) + list(self.rew_net.parameters()), lr=2e-3)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=6e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=6e-4)
        self.buffer = TransitionBuffer(obs_dim, act_dim)

    def pretrain_world_model(self, steps: int = 40, batch_size: int = 64) -> None:
        """与 RSSM 类似，先用随机数据预热单步动力学模型和奖励模型。"""
        for _ in range(steps):
            o, a, r, o2, _ = self.buffer.sample(batch_size, self.rng)
            inp = torch.cat([o, a], dim=-1)
            pred_o2 = o + self.dyn_net(inp)
            pred_r = self.rew_net(inp)
            wm_loss = 10.0 * F.mse_loss(pred_o2, o2) + 15.0 * F.mse_loss(pred_r, r * self.reward_scale)
            self.wm_opt.zero_grad()
            wm_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.dyn_net.parameters()) + list(self.rew_net.parameters()), 10.0)
            self.wm_opt.step()

    def _compute_lambda_returns(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """计算想象轨迹上的 lambda-回报，逻辑与 DreamerRSSMAgent 完全一致。"""
        H = rewards.shape[0]
        rets = torch.zeros_like(rewards)
        nxt = values[-1]
        for t in reversed(range(H)):
            nxt = rewards[t] + self.gamma * ((1.0 - self.lam) * values[t + 1] + self.lam * nxt)
            rets[t] = nxt
        return rets

    def train_step(self, batch_size: int = 64) -> Dict[str, float]:
        """执行一次 MLP-MBRL 训练步：更新前馈世界模型 -> 观测空间想象 H 步更新 Actor -> 更新 Critic。"""
        # 1. 更新前馈动力学模型与奖励模型
        o, a, r, o2, _ = self.buffer.sample(batch_size, self.rng)
        inp = torch.cat([o, a], dim=-1)
        pred_o2 = o + self.dyn_net(inp)
        pred_r = self.rew_net(inp)

        wm_loss = 10.0 * F.mse_loss(pred_o2, o2) + 15.0 * F.mse_loss(pred_r, r * self.reward_scale)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.dyn_net.parameters()) + list(self.rew_net.parameters()), 10.0)
        self.wm_opt.step()

        # 2. 在原始观测空间里向前想象 H 步更新 Actor（冻结世界模型与目标 Critic）
        for p in list(self.dyn_net.parameters()) + list(self.rew_net.parameters()) + list(self.target_critic.parameters()):
            p.requires_grad_(False)

        s = o.detach()  # 从真实观测批次出发
        states = [s]
        imag_rews, imag_ents = [], []
        for _ in range(self.horizon):
            act, ent = self.actor.sample(s, deterministic=False)
            sa = torch.cat([s, act], dim=-1)
            r_hat = self.rew_net(sa)
            # 裁剪预测状态在 [-10, 10] 内，防止单步前馈模型多步滚动时数值爆炸
            s = torch.clamp(s + self.dyn_net(sa), -10.0, 10.0)
            states.append(s)
            imag_rews.append(r_hat)
            imag_ents.append(ent)

        states_t = torch.stack(states, dim=0)
        rews_t = torch.stack(imag_rews, dim=0)
        ents_t = torch.stack(imag_ents, dim=0)
        vals_t = self.target_critic(states_t)
        lam_rets = self._compute_lambda_returns(rews_t, vals_t)
        discounts = (self.gamma ** torch.arange(self.horizon, dtype=torch.float32)).view(-1, 1, 1)

        actor_loss = -(discounts * (lam_rets + 2e-3 * ents_t)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        # 解冻世界模型与目标 Critic
        for p in list(self.dyn_net.parameters()) + list(self.rew_net.parameters()) + list(self.target_critic.parameters()):
            p.requires_grad_(True)

        # 3. 更新 Critic 并软更新目标 Critic
        pred_v = self.critic(states_t[:-1].detach())
        critic_loss = (discounts * F.mse_loss(pred_v, lam_rets.detach(), reduction="none")).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(0.98).add_(0.02 * p.data)

        return {"wm_loss": float(wm_loss.item())}

    @torch.no_grad()
    def collect_episode(self, env, random_policy: bool = False, explore_noise: float = 0.25, eval_mode: bool = False) -> float:
        """在真实环境中运行一个回合；训练模式下将单步转移存入回放池。"""
        obs = env.reset()
        ep_ret = 0.0
        for _ in range(env.max_episode_steps):
            if random_policy:
                act = self.rng.uniform(-self.act_limit, self.act_limit, size=(self.act_dim,)).astype(np.float32)
            else:
                a_t, _ = self.actor.sample(torch.from_numpy(obs).unsqueeze(0), deterministic=eval_mode)
                act = a_t.squeeze(0).numpy().astype(np.float32)
                if not eval_mode and explore_noise > 0.0:
                    act = np.clip(
                        act + self.rng.normal(0.0, explore_noise, size=act.shape).astype(np.float32),
                        -self.act_limit,
                        self.act_limit,
                    )
            next_obs, rew, done, info = env.step(act)
            ep_ret += float(info.get("unscaled_reward", rew))
            if not eval_mode:
                self.buffer.add(obs, act, rew, next_obs, False)
            obs = next_obs
            if done:
                break
        return ep_ret
