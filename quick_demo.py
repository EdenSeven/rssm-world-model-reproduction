"""
Dreamer-RSSM 世界模型 1 分钟快速体验脚本（单随机种子演示）。

【小白导读：这个脚本是干嘛的？】
如果你是第一次接触世界模型，推荐先运行这个脚本，它完整走了一遍
“世界模型强化学习（Dreamer）”的四大核心阶段，只需约 1 分钟就能在 CPU 上看到摆杆学会立起来：
  1. 随机收集经验（Seed Episodes）：先乱动 5 个回合，攒一点基础物理数据；
  2. 世界模型预热（Warm-up）：先光练“世界模型”（大脑里的物理模拟器），让它大概懂重力与惯性；
  3. 边互动边在脑海里做梦训练（Imagination Training）：
     每在真实环境玩 1 个回合，就在大脑的世界模型里“做梦推演”并更新 10 次策略（Actor-Critic）；
  4. 开环推演评估（Open-loop Rollout）：
     先让模型看 10 步真实画面，然后“蒙上眼睛”只凭动作连续预测未来 15 步，检验世界模型准不准。

运行方式：
    python quick_demo.py --mode mdp --episodes 55
    python quick_demo.py --mode pomdp --episodes 55
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from envs import make_env
from rssm import DreamerRSSMAgent, RSSMConfig


def main():
    # 解析命令行参数：选择 MDP 还是 POMDP、总回合数、随机种子
    parser = argparse.ArgumentParser(description="Quick single-seed demo of Dreamer-RSSM.")
    parser.add_argument("--mode", type=str, default="mdp", choices=["mdp", "pomdp"], help="Benchmark mode")
    parser.add_argument("--episodes", type=int, default=55, help="Total episodes (200 steps/episode)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    t0 = time.time()
    # 创建训练环境 env 和独立的评估环境 eval_env（使用不同的随机种子避免评测过拟合）
    env = make_env(mode=args.mode, seed=args.seed)
    eval_env = make_env(mode=args.mode, seed=1000 + args.seed)

    # 根据环境的观测维度、动作维度构建 RSSM 配置与智能体
    cfg = RSSMConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, act_limit=env.act_limit)
    agent = DreamerRSSMAgent(cfg, seed=args.seed)

    print(f"=== Dreamer-RSSM Quick Demo | mode={args.mode.upper()} | episodes={args.episodes} ===", flush=True)

    # 【阶段 1】随机探索 5 个回合（共 5 * 200 = 1000 步），填充经验回放池
    for _ in range(5):
        agent.collect_episode(env, random_policy=True)

    # 【阶段 2】世界模型预热：用初始随机数据先把 RSSM 训练 100 步
    # 如果世界模型一开始全是乱猜的，后面在梦里练策略就会把策略带偏，所以必须先预热
    agent.pretrain_world_model(steps=100)
    print(f"[Warm-up done in {time.time() - t0:.1f}s] Starting imagination training...", flush=True)

    # 【阶段 3】主训练循环：交替进行“脑内做梦学习”和“真实环境采样”
    for ep in range(6, args.episodes + 1):
        # 每次收集新数据前，先做 10 步“世界模型更新 + 潜空间想象 Actor-Critic 更新”
        for _ in range(10):
            m = agent.train_step()

        # 探索噪声随训练进度线性衰减：前期多加噪声鼓励尝试（0.30），后期减小噪声稳步收敛（最低 0.10）
        exp_noise = max(0.10, 0.30 * (1.0 - ep / (args.episodes * 1.2)))
        # 用当前策略去真实环境交互 1 个回合，并把新轨迹存入回放池
        agent.collect_episode(env, random_policy=False, explore_noise=exp_noise)

        # 每 5 个回合在评估环境里“关闭探索噪声（eval_mode=True）”跑 5 局，看看真实控制水平
        # 注：Pendulum-v1 奖励恒为负数，0 分是理论完美分，一般达到 -150 ~ -200 就说明已经稳稳立起来了
        if ep % 5 == 0 or ep == args.episodes:
            eval_rets = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(5)]
            print(
                f"Episode {ep:02d}/{args.episodes} (steps={ep*200:5d}) | "
                f"Eval Return = {np.mean(eval_rets):7.1f} +/- {np.std(eval_rets):5.1f} | "
                f"WM Loss = {m['wm_loss']:.3f} | Elapsed = {time.time() - t0:.1f}s",
                flush=True,
            )

    # 【阶段 4】开环 15 步推演测试：检验世界模型对物理动力学和奖励的预测精度
    # 故意混入 3 条随机策略轨迹和 2 条学会的策略轨迹，全面测试模型在各种状态下的预测能力
    test_eps = []
    for i in range(5):
        pe = make_env(mode=args.mode, seed=5000 + i)
        _, ep_d = agent.collect_episode(pe, random_policy=(i < 3), eval_mode=True)
        test_eps.append(ep_d)
        pe.close()

    # 先看 10 步真实观测（context_len=10），再蒙眼连续预测 15 步（rollout_steps=15）
    rollout = agent.evaluate_open_loop_rollout(test_eps, context_len=10, rollout_steps=15)
    print(
        f"\nDone in {time.time() - t0:.1f}s! "
        f"15-step Open-loop RMSE = {rollout['rmse_curve'][-1]:.3f}, Reward R^2 = {rollout['rew_r2']:.3f}",
        flush=True,
    )
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
