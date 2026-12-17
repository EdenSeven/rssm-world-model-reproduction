"""
DreamerV3 (Nature 2025) 世界模型 1 分钟快速体验脚本（单随机种子演示）。

【小白导读：这个脚本是干嘛的？】
运行本脚本可以体验 2025 年 Nature 正刊 DreamerV3 的核心威力——
**完全同一套超参数**，直接通吃三种不同基准：
  1. `mdp`     ：完全可观测倒立摆
  2. `pomdp`   ：隐藏角速度 + 含噪倒立摆
  3. `scale100`：奖励突然放大 100 倍（[-160000, 0]），测试 Symlog + Two-Hot + 百分位归一化！

运行方式：
    python quick_demo.py --mode mdp --episodes 55
    python quick_demo.py --mode pomdp --episodes 55
    python quick_demo.py --mode scale100 --episodes 55
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from envs import make_env
from rssm import DreamerV3Agent, DreamerV3Config


def main():
    torch.set_num_threads(1)  # 单线程运行小矩阵网络，避免 PyTorch 多线程调度开销反而变慢
    parser = argparse.ArgumentParser(description="Quick single-seed demo of DreamerV3 (Nature 2025).")
    parser.add_argument("--mode", type=str, default="mdp", choices=["mdp", "pomdp", "scale100"], help="Benchmark mode")
    parser.add_argument("--episodes", type=int, default=55, help="Total episodes (200 steps/episode)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    t0 = time.time()
    env = make_env(mode=args.mode, seed=args.seed)
    eval_env = make_env(mode=args.mode, seed=1000 + args.seed)

    # DreamerV3 统一固定超参数：不针对任何模式手动修改 reward_scale 或学习率！
    cfg = DreamerV3Config(obs_dim=env.obs_dim, act_dim=env.act_dim, act_limit=env.act_limit)
    agent = DreamerV3Agent(cfg, seed=args.seed)

    print(f"=== DreamerV3 (Nature 2025) Demo | mode={args.mode.upper()} | episodes={args.episodes} ===", flush=True)

    # 1. 随机探索 5 个回合，积累初始物理轨迹
    for _ in range(5):
        agent.collect_episode(env, random_policy=True)

    # 2. 世界模型预热 60 步
    agent.pretrain_world_model(steps=60)
    print(f"[Warm-up done in {time.time() - t0:.1f}s] Starting DreamerV3 latent imagination...", flush=True)

    # 3. 交替进行世界模型更新、潜空间做梦训练、真实环境交互
    for ep in range(6, args.episodes + 1):
        for _ in range(8):
            m = agent.train_step()

        exp_noise = max(0.10, 0.30 * (1.0 - ep / (args.episodes * 1.2)))
        agent.collect_episode(env, random_policy=False, explore_noise=exp_noise)

        if ep % 5 == 0 or ep == args.episodes:
            eval_rets = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(5)]
            print(
                f"Episode {ep:02d}/{args.episodes} (steps={ep*200:5d}) | "
                f"Eval Return = {np.mean(eval_rets):7.1f} +/- {np.std(eval_rets):5.1f} | "
                f"WM Loss = {m['wm_loss']:.3f} | RetScale = {m['ret_scale']:6.1f} | "
                f"Elapsed = {time.time() - t0:.1f}s",
                flush=True,
            )

    # 4. 15 步开环推演测试
    test_eps = []
    for i in range(5):
        pe = make_env(mode=args.mode, seed=5000 + i)
        _, ep_d = agent.collect_episode(pe, random_policy=(i < 3), eval_mode=True)
        test_eps.append(ep_d)
        pe.close()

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
