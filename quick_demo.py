"""
1-minute local quick demo of Dreamer-RSSM on Pendulum-v1 (MDP or POMDP).

Usage:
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
    parser = argparse.ArgumentParser(description="Quick single-seed demo of Dreamer-RSSM.")
    parser.add_argument("--mode", type=str, default="mdp", choices=["mdp", "pomdp"], help="Benchmark mode")
    parser.add_argument("--episodes", type=int, default=55, help="Total episodes (200 steps/episode)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    t0 = time.time()
    env = make_env(mode=args.mode, seed=args.seed)
    eval_env = make_env(mode=args.mode, seed=1000 + args.seed)
    cfg = RSSMConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, act_limit=env.act_limit)
    agent = DreamerRSSMAgent(cfg, seed=args.seed)

    print(f"=== Dreamer-RSSM Quick Demo | mode={args.mode.upper()} | episodes={args.episodes} ===", flush=True)
    for _ in range(5):
        agent.collect_episode(env, random_policy=True)
    agent.pretrain_world_model(steps=100)
    print(f"[Warm-up done in {time.time() - t0:.1f}s] Starting imagination training...", flush=True)

    for ep in range(6, args.episodes + 1):
        for _ in range(10):
            m = agent.train_step()
        exp_noise = max(0.10, 0.30 * (1.0 - ep / (args.episodes * 1.2)))
        agent.collect_episode(env, random_policy=False, explore_noise=exp_noise)
        if ep % 5 == 0 or ep == args.episodes:
            eval_rets = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(5)]
            print(
                f"Episode {ep:02d}/{args.episodes} (steps={ep*200:5d}) | "
                f"Eval Return = {np.mean(eval_rets):7.1f} +/- {np.std(eval_rets):5.1f} | "
                f"WM Loss = {m['wm_loss']:.3f} | Elapsed = {time.time() - t0:.1f}s",
                flush=True,
            )

    # Evaluate 15-step open-loop rollout accuracy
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
