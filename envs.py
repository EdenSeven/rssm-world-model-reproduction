"""
DreamerV3 (Nature 2025) 世界模型实验复现的环境封装模块（Environment Wrappers）。

================================================================================
【小白导读：为什么需要 MDP、POMDP 和 Scale-100x 三种基准环境？】
================================================================================
为了全面复现 Nature 2025 论文《DreamerV3: Mastering diverse control tasks through world models》
的核心思想——“一套固定超参数通吃不同观测条件与任意奖励尺度”，本文件基于经典的倒立摆物理环境
`Pendulum-v1` 封装了三大基准测试：

1. `mdp`（完全可观测马尔可夫决策过程）：
   - 智能体能看到完整的 3 维物理状态：[cos(theta), sin(theta), theta_dot / 8.0]。
   - 没有观测噪声，也没有动作抖动。用于验证世界模型的基础控制与样本效率。

2. `pomdp`（部分可观测 + 含噪环境）：
   - 故意隐藏角速度 theta_dot，只提供 2 维角度观测：[cos(theta), sin(theta)]；
   - 同时在观测上叠加高斯传感器噪声（默认 std=0.05），在动作上叠加执行器抖动（默认 std=0.05）。
   - 用于考验 RSSM 的循环记忆 h_t（从连续几帧画面反推速度）与随机潜状态 z_t（抗噪能力）。

3. `scale100`（100 倍奖励尺度缩放基准 —— DreamerV3 尺度不变性的试金石！）：
   - 观测仍然是完整的 3 维状态，但环境返回的每一步奖励都被硬生生放大 100 倍：
     单步奖励从原本的 [-16.27, 0] 变成 [-1627, 0]，整局回报变成 [-160000, 0]！
   - 传统算法（DreamerV2 / SAC / PPO / MLP-MBRL）通常依赖针对普通奖励尺度调好的超参数
     （如固定 reward_scale=0.1、固定学习率或固定熵系数），一旦奖励突然放大 100 倍，梯度和价值损失
     就会瞬间爆炸或被熵压垮，策略直接崩溃；
   - 而 DreamerV3 依靠 Symlog + Two-Hot 分布回归 + 5%–95% 百分位回报归一化，在不修改任何
     超参数的前提下，就能做到几乎“无感”适配 100 倍尺度变化！
   - 为了跨基准横向对比，环境中 `info["unscaled_reward"]` 会保留未缩放的原始物理奖励，
     评测打印统一汇报可比的原始尺度回报（[-1600, 0]），但训练时智能体看到的必须是真真切切的 100x 奖励！
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class PendulumBenchmarkEnv:
    """统一封装 MDP、POMDP-含噪 与 Scale-100x 三种倒立摆控制基准的环境类。"""

    def __init__(
        self,
        mode: str = "mdp",
        obs_noise_std: float = 0.05,
        act_noise_std: float = 0.05,
        reward_mult: float = 1.0,
        seed: int = 0,
    ):
        """
        初始化基准环境。

        参数说明：
            mode: "mdp"（全观测）、"pomdp"（隐藏角速度 + 噪声）或 "scale100"（全观测 + 奖励放大 100 倍）。
            obs_noise_std: 观测噪声标准差（0 表示无噪声）。
            act_noise_std: 动作执行噪声标准差（仅在 pomdp 下默认启用）。
            reward_mult: 奖励放大倍数（mdp/pomdp 为 1.0，scale100 为 100.0）。
            seed: 随机种子，确保实验严格可复现。
        """
        assert mode in ("mdp", "pomdp", "scale100"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.obs_noise_std = float(obs_noise_std)
        self.act_noise_std = float(act_noise_std) if mode == "pomdp" else 0.0
        self.reward_mult = float(reward_mult)

        # 创建 Gymnasium 官方倒立摆物理仿真引擎
        self.env = gym.make("Pendulum-v1")
        self.rng = np.random.default_rng(seed)
        self._seed = seed

        # 观测维度：POMDP 隐藏了角速度只有 2 维，其余模式（MDP / Scale-100x）为 3 维
        self.obs_dim = 2 if mode == "pomdp" else 3
        self.act_dim = 1
        self.act_limit = float(self.env.action_space.high[0])  # 力矩上限 [-2.0, +2.0]
        self.max_episode_steps = 200

    def _process_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        """
        将物理引擎输出的原始观测 raw_obs 加工成智能体可见的观测：
        - POMDP：只保留 [cos(theta), sin(theta)]；
        - MDP / Scale-100x：保留 3 维，并把角速度从 [-8, 8] 归一化到 [-1, 1]；
        - 若设定了观测噪声，则叠加零均值高斯噪声。
        """
        if self.mode == "pomdp":
            obs = raw_obs[:2].astype(np.float32).copy()
        else:
            obs = raw_obs.astype(np.float32).copy()
            obs[2] = obs[2] / 8.0
        if self.obs_noise_std > 0.0:
            obs = obs + self.rng.normal(0.0, self.obs_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def reset(self, seed: int | None = None) -> np.ndarray:
        """重置环境开始新回合，返回加工后的初始观测。"""
        if seed is not None:
            raw_obs, _ = self.env.reset(seed=seed)
            self.rng = np.random.default_rng(seed)
        else:
            raw_obs, _ = self.env.reset()
        return self._process_obs(raw_obs)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """
        在环境中推进一个物理步。

        返回：
            next_obs: 下一步观测
            scaled_reward: 返回给智能体训练的奖励（在 scale100 模式下是原始奖励 * 100）
            done: 回合是否结束
            info: 附加字典，包含：
                - "true_state": 上帝视角的未加噪原始物理状态 [cos, sin, theta_dot]
                - "unscaled_reward": 未乘倍数的原始物理奖励，供跨基准统一评估打分
        """
        act = np.asarray(action, dtype=np.float32).reshape(self.act_dim)
        act_exec = act.copy()
        if self.act_noise_std > 0.0:
            act_exec = act_exec + self.rng.normal(0.0, self.act_noise_std, size=act_exec.shape).astype(np.float32)
        act_exec = np.clip(act_exec, -self.act_limit, self.act_limit)

        raw_obs, reward, terminated, truncated, info = self.env.step(act_exec)
        done = bool(terminated or truncated)
        info = dict(info)
        info["true_state"] = raw_obs.astype(np.float32)
        info["unscaled_reward"] = float(reward)

        scaled_reward = float(reward) * self.reward_mult
        return self._process_obs(raw_obs), scaled_reward, done, info

    def close(self) -> None:
        """关闭底层 Gymnasium 环境，释放资源。"""
        self.env.close()


def make_env(
    mode: str = "mdp",
    obs_noise_std: float | None = None,
    act_noise_std: float | None = None,
    reward_mult: float | None = None,
    seed: int = 0,
) -> PendulumBenchmarkEnv:
    """
    便捷工厂函数：根据基准模式自动设置默认的噪声强度与奖励缩放倍数。
    - mdp:      obs_noise=0.0,  act_noise=0.0,  reward_mult=1.0
    - pomdp:    obs_noise=0.05, act_noise=0.05, reward_mult=1.0
    - scale100: obs_noise=0.0,  act_noise=0.0,  reward_mult=100.0
    """
    if obs_noise_std is None:
        obs_noise_std = 0.05 if mode == "pomdp" else 0.0
    if act_noise_std is None:
        act_noise_std = 0.05 if mode == "pomdp" else 0.0
    if reward_mult is None:
        reward_mult = 100.0 if mode == "scale100" else 1.0
    return PendulumBenchmarkEnv(
        mode=mode,
        obs_noise_std=obs_noise_std,
        act_noise_std=act_noise_std,
        reward_mult=reward_mult,
        seed=seed,
    )
