"""
RSSM 世界模型实验复现的环境封装模块（Environment Wrappers）。

【小白导读：什么是“环境”？什么是 MDP 和 POMDP？】
在强化学习（RL）和世界模型（World Model）中，智能体（Agent）就像一个玩游戏的玩家，
而“环境（Environment）”就是游戏本身：玩家输出动作（Action），环境根据物理规律
给出新的观测画面（Observation）和得分（Reward）。

本文件基于 Gymnasium 经典的倒立摆任务 `Pendulum-v1`（目标：给摆杆施加左右力矩，
把它甩到竖直向上的位置并稳住），封装了两种难度不同的测试基准：
1. MDP 倒立摆（`mode="mdp"`，完全可观测马尔可夫决策过程）：
   - 玩家能看到完整的 3 维物理状态：[cos(theta), sin(theta), theta_dot]
     分别代表：摆杆角度的余弦、正弦（合起来精确表示摆杆指向哪个方向）以及角速度（转得多快）。
   - 因为当前这一帧的信息就足够推断下一帧，所以叫“完全可观测（MDP）”。
2. POMDP 含噪倒立摆（`mode="pomdp"`，部分可观测马尔可夫决策过程）：
   - 故意隐藏了角速度 `theta_dot`，玩家只能看到 2 维角度信息：[cos(theta), sin(theta)]。
   - 同时在观测上叠加高斯传感器噪声（看不太清），在动作上叠加执行器过程噪声（手会抖）。
   - 这就像只给你看一张静态照片，你不知道摆杆现在是往左转还是往右转、转得有多快；
     必须靠“记忆”把连续几帧画面串起来，才能推断出隐藏的速度！
   - 这正是考验世界模型（特别是带循环记忆 GRU 的 RSSM）最核心的试金石。
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class PendulumBenchmarkEnv:
    """统一封装 MDP 与 POMDP-含噪 两种倒立摆控制基准的环境类。"""

    def __init__(
        self,
        mode: str = "mdp",
        obs_noise_std: float = 0.05,
        act_noise_std: float = 0.05,
        seed: int = 0,
    ):
        """
        初始化环境。

        参数说明：
            mode: "mdp"（全观测）或 "pomdp"（隐藏角速度 + 噪声）。
            obs_noise_std: 观测噪声的标准差（模拟传感器测量误差；0 表示无噪声）。
            act_noise_std: 动作过程噪声的标准差（模拟电机控制抖动；仅在 pomdp 下启用）。
            seed: 随机种子，保证每次实验结果可复现。
        """
        assert mode in ("mdp", "pomdp"), f"Unsupported mode: {mode}"
        self.mode = mode
        # 记录观测噪声标准差（由外部或 make_env 传入，MDP 默认 0.0，POMDP 默认 0.05）
        self.obs_noise_std = float(obs_noise_std) if mode == "pomdp" else float(obs_noise_std)
        # 动作噪声仅在 POMDP 模式下开启，MDP 模式下强制为 0（无执行抖动）
        self.act_noise_std = float(act_noise_std) if mode == "pomdp" else 0.0

        # 创建 Gymnasium 官方的倒立摆物理仿真环境
        self.env = gym.make("Pendulum-v1")
        # 独立的 NumPy 随机数生成器，用于生成可控的观测/动作噪声
        self.rng = np.random.default_rng(seed)
        self._seed = seed

        # 观测维度：MDP 为 3 维 [cos, sin, theta_dot]，POMDP 隐藏速度后只剩 2 维 [cos, sin]
        self.obs_dim = 3 if mode == "mdp" else 2
        # 动作维度：1 维连续力矩（标量，正负号代表顺时针/逆时针用力）
        self.act_dim = 1
        # 动作幅值上限：Pendulum-v1 中力矩范围是 [-2.0, +2.0]
        self.act_limit = float(self.env.action_space.high[0])
        # 每个回合（Episode）固定最多运行 200 步
        self.max_episode_steps = 200

    def _process_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        """
        将底层物理引擎输出的原始观测 raw_obs 加工成提供给智能体的观测：
        - POMDP 模式：截断掉第 3 维（角速度），只保留前 2 维角度信息。
        - MDP 模式：保留全部 3 维，但把角速度除以 8.0 归一化到 [-1, 1]，
          与 cos/sin 的数值尺度对齐，防止神经网络训练时梯度不稳定。
        - 若开启观测噪声，则叠加上均值为 0 的高斯白噪声。
        """
        if self.mode == "pomdp":
            obs = raw_obs[:2].astype(np.float32).copy()
        else:
            obs = raw_obs.astype(np.float32).copy()
            obs[2] = obs[2] / 8.0  # 将角速度从 [-8, 8] 缩放到 [-1, 1] 区间
        if self.obs_noise_std > 0.0:
            obs = obs + self.rng.normal(0.0, self.obs_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def reset(self, seed: int | None = None) -> np.ndarray:
        """
        重置环境开始一个新回合（摆杆回到随机初始角度和角速度）。
        返回加工后的初始观测 obs。
        """
        if seed is not None:
            raw_obs, _ = self.env.reset(seed=seed)
            # 若指定了新种子，同步重置噪声生成器，保证评测完全一致
            self.rng = np.random.default_rng(seed)
        else:
            raw_obs, _ = self.env.reset()
        return self._process_obs(raw_obs)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """
        在环境中执行一步动作。

        流程：
        1. 将智能体输出的动作整理成 1 维 float32 数组；
        2. 如果有动作过程噪声（POMDP 模式），给动作加上随机抖动；
        3. 用 np.clip 把动作裁剪到合法物理范围 [-act_limit, +act_limit]；
        4. 调用底层物理引擎推进一帧，得到新的真实状态、奖励和结束标志；
        5. 在 info["true_state"] 中偷偷保存未经隐藏和加噪的真实物理状态，
           仅用于实验结束后的轨迹画图分析，绝对不给智能体训练时看！
        """
        act = np.asarray(action, dtype=np.float32).reshape(self.act_dim)
        act_exec = act.copy()
        if self.act_noise_std > 0.0:
            act_exec = act_exec + self.rng.normal(0.0, self.act_noise_std, size=act_exec.shape).astype(np.float32)
        act_exec = np.clip(act_exec, -self.act_limit, self.act_limit)

        raw_obs, reward, terminated, truncated, info = self.env.step(act_exec)
        # terminated=任务自然结束，truncated=达到最大步数 200 截断，任一为真即回合结束
        done = bool(terminated or truncated)
        info = dict(info)
        # 保存上帝视角的真实物理状态 [cos(theta), sin(theta), theta_dot]，方便画控制曲线
        info["true_state"] = raw_obs.astype(np.float32)
        return self._process_obs(raw_obs), float(reward), done, info

    def close(self) -> None:
        """关闭底层 Gymnasium 环境，释放资源。"""
        self.env.close()


def make_env(
    mode: str = "mdp",
    obs_noise_std: float | None = None,
    act_noise_std: float | None = None,
    seed: int = 0,
) -> PendulumBenchmarkEnv:
    """
    便捷工厂函数：根据 mode 自动填充合理的默认噪声参数并创建环境。
    - MDP 默认：无观测噪声（0.0），无动作噪声（0.0）。
    - POMDP 默认：观测噪声 0.05，动作噪声 0.05。
    """
    if obs_noise_std is None:
        obs_noise_std = 0.0 if mode == "mdp" else 0.05
    if act_noise_std is None:
        act_noise_std = 0.0 if mode == "mdp" else 0.05
    return PendulumBenchmarkEnv(
        mode=mode,
        obs_noise_std=obs_noise_std,
        act_noise_std=act_noise_std,
        seed=seed,
    )
