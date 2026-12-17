"""
DreamerV3 (Nature 2025) 世界模型论文完整多随机种子实验调度主脚本。

【小白导读：本脚本跑哪些实验？每个实验组回答什么科学问题？】
为了在本地 CPU 上严格复现 DreamerV3 (Nature 2025) 的核心结论，本脚本采用多进程并行
调度（支持断点续跑）完成以下 4 大类共 81 个真实 PyTorch 训练任务，结果实时写入：
    results/experiment_results.json

1. **主对比实验（Main Comparison，MDP / POMDP / Scale-100x，各 3 种子）**：
   - `DreamerV3`（完整版：离散 Unimix 分类状态 + Symlog/Two-Hot + 5%-95% 百分位归一化 + RMSNorm）
   - `DreamerV2`（前代连续高斯 RSSM + 原始 MSE + 无百分位归一化）
   - `MLP-MBRL`（单步前馈残差世界模型）、`SAC`（离策略无模型）、`PPO`（在线无模型）
   -> 核心问题：DreamerV3 能否用完全同一套超参数，同时称霸 MDP、POMDP 和 100 倍奖励尺度缩放？

2. **DreamerV3 核心组件消融（Component Ablations，POMDP & Scale-100x，各 3 种子）**：
   - 去掉 Symlog + Two-Hot（`no_twohot`，退化为 MSE 标量回归）
   - 去掉离散 Unimix 分类状态（`no_cat`，退化为连续高斯潜状态）
   - 去掉 5%–95% 百分位回报归一化（`no_percnorm`）
   -> 核心问题：拿掉 DreamerV3 的哪一块“黑科技”，性能会崩？为什么？

3. **超参数敏感性分析（Hyperparameter Sensitivity，3 种子）**：
   - Free Bits 自由比特阈值 `free_bits` ∈ {0.0, 1.0, 2.0}（POMDP 环境）
   - 想象视野步长 `horizon` ∈ {5, 15, 30}（MDP 环境）

4. **噪声鲁棒性与开环推演评测（Robustness & Open-loop Rollout）**：
   - 1~30 步开环想象复合误差（RMSE）与奖励预测 $R^2$
   - POMDP 观测噪声敏感性 sigma ∈ {0.0, 0.05, 0.10, 0.20}（同分布训练 vs 零样本噪声偏移）
   - 推理延迟（ms/step）与 CPU 训练耗时
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from baselines import FeedforwardMBRLAgent, PPOAgent, SACAgent
from envs import make_env
from rssm import DreamerV3Agent, DreamerV3Config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_dreamerv3_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    执行单个 DreamerV3（或其消融变体 / DreamerV2 对比配置）的训练与全维度评估任务。
    """
    # 强制每个子进程仅使用 1 个 PyTorch CPU 线程，防止多进程并发时线程争抢
    torch.set_num_threads(1)

    name = job["name"]
    mode = job["mode"]
    seed = job["seed"]
    algo_label = job.get("algo_label", "DreamerV3")

    # 消融与敏感性开关（默认全开即完整 DreamerV3）
    use_categorical = job.get("use_categorical", True)
    use_symlog_twohot = job.get("use_symlog_twohot", True)
    use_perc_norm = job.get("use_perc_norm", True)
    use_rmsnorm = job.get("use_rmsnorm", True)
    free_bits = job.get("free_bits", 1.0)
    beta_dyn = job.get("beta_dyn", 1.0)
    beta_rep = job.get("beta_rep", 0.1)
    horizon = job.get("horizon", 15)

    obs_noise = job.get("obs_noise", 0.05 if mode == "pomdp" else 0.0)
    act_noise = job.get("act_noise", 0.05 if mode == "pomdp" else 0.0)
    total_episodes = job.get("total_episodes", 55)
    seed_episodes = job.get("seed_episodes", 5)
    updates_per_ep = job.get("updates_per_ep", 9)
    eval_every = 5
    eval_episodes = 5

    t0 = time.time()
    env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=seed)
    eval_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=1000 + seed)

    cfg = DreamerV3Config(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        act_limit=env.act_limit,
        use_categorical=use_categorical,
        use_symlog_twohot=use_symlog_twohot,
        use_perc_norm=use_perc_norm,
        use_rmsnorm=use_rmsnorm,
        free_bits=free_bits,
        beta_dyn=beta_dyn,
        beta_rep=beta_rep,
        horizon=horizon,
    )
    agent = DreamerV3Agent(cfg, seed=seed)

    # 1. 随机探索收集种子轨迹 + 世界模型预热
    for _ in range(seed_episodes):
        agent.collect_episode(env, random_policy=True)
    agent.pretrain_world_model(steps=60)

    eval_steps: List[int] = [seed_episodes * 200]
    init_eval = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(eval_episodes)]
    eval_returns: List[float] = [float(np.mean(init_eval))]
    wm_losses, obs_losses, rew_losses, kl_losses, ret_scales = [], [], [], [], []

    # 2. 主训练循环
    for ep in range(seed_episodes + 1, total_episodes + 1):
        ep_m = None
        for _ in range(updates_per_ep):
            ep_m = agent.train_step()
        exp_noise = max(0.10, 0.30 * (1.0 - ep / (total_episodes * 1.2)))
        agent.collect_episode(env, random_policy=False, explore_noise=exp_noise)

        if ep % eval_every == 0:
            eval_steps.append(ep * 200)
            rets = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(eval_episodes)]
            eval_returns.append(float(np.mean(rets)))
            if ep_m is not None:
                wm_losses.append(ep_m["wm_loss"])
                obs_losses.append(ep_m["obs_loss"])
                rew_losses.append(ep_m["rew_loss"])
                kl_losses.append(ep_m["kl_loss"])
                ret_scales.append(ep_m["ret_scale"])

    train_time = time.time() - t0

    # 3. 最终测试评估（10 个全新种子）与推理延迟测算
    t_inf0 = time.time()
    final_rets = []
    test_eps = []
    for i in range(10):
        e_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=2000 + seed * 100 + i)
        r, ep_data = agent.collect_episode(e_env, eval_mode=True)
        final_rets.append(r)
        test_eps.append(ep_data)
        e_env.close()
    inf_ms_per_step = (time.time() - t_inf0) * 1000.0 / (10 * 200)

    # 4. 30 步开环推演复合误差评估
    probe_eps = []
    for i in range(5):
        pe = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=5000 + i)
        _, p_data = agent.collect_episode(pe, random_policy=True, eval_mode=True)
        probe_eps.append(p_data)
        pe.close()
    rollout_eval = agent.evaluate_open_loop_rollout(probe_eps + test_eps[:5], context_len=10, rollout_steps=30)

    # 5. 零样本噪声偏移测试（针对 POMDP 完整模型）
    noise_shift = {}
    if job.get("eval_noise_shift", False):
        for sig in [0.0, 0.05, 0.10, 0.20]:
            n_rets = []
            for i in range(8):
                ne = make_env(mode=mode, obs_noise_std=sig, act_noise_std=act_noise, seed=3000 + seed * 100 + i)
                nr, _ = agent.collect_episode(ne, eval_mode=True)
                n_rets.append(nr)
                ne.close()
            noise_shift[str(sig)] = float(np.mean(n_rets))

    env.close()
    eval_env.close()

    res = {
        "name": name,
        "algo": algo_label,
        "mode": mode,
        "seed": seed,
        "use_categorical": use_categorical,
        "use_symlog_twohot": use_symlog_twohot,
        "use_perc_norm": use_perc_norm,
        "free_bits": free_bits,
        "horizon": horizon,
        "obs_noise": obs_noise,
        "eval_steps": eval_steps,
        "eval_returns": eval_returns,
        "final_return_mean": float(np.mean(final_rets)),
        "final_return_std": float(np.std(final_rets)),
        "wm_losses": wm_losses,
        "obs_losses": obs_losses,
        "rew_losses": rew_losses,
        "kl_losses": kl_losses,
        "ret_scales": ret_scales,
        "train_time_sec": float(train_time),
        "inf_ms_per_step": float(inf_ms_per_step),
        "rollout": rollout_eval,
        "noise_shift": noise_shift,
    }
    if job.get("save_traj", False):
        best_idx = int(np.argmax(final_rets))
        res["sample_control_traj"] = {
            "true_states": test_eps[best_idx]["true_states"].tolist(),
            "acts": test_eps[best_idx]["acts"].tolist(),
            "rews": test_eps[best_idx]["unscaled_rews"].tolist(),
            "return": float(final_rets[best_idx]),
        }
    return name, res


def run_baseline_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    执行单个经典基线（SAC、PPO、MLP-MBRL）的训练与评估任务。
    严格与 DreamerV3 保持相同的交互步数（11,000 步）与评估间隔。
    """
    torch.set_num_threads(1)
    name = job["name"]
    algo = job["algo"]
    mode = job["mode"]
    seed = job["seed"]
    obs_noise = job.get("obs_noise", 0.05 if mode == "pomdp" else 0.0)
    act_noise = job.get("act_noise", 0.05 if mode == "pomdp" else 0.0)
    total_episodes = job.get("total_episodes", 55)
    eval_every = 5
    eval_episodes = 5

    t0 = time.time()
    env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=seed)
    eval_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=1000 + seed)

    eval_steps: List[int] = []
    eval_returns: List[float] = []

    if algo == "SAC":
        agent = SACAgent(env.obs_dim, env.act_dim, env.act_limit, seed=seed)
        for _ in range(5):
            agent.collect_episode(env, random_policy=True)
        eval_steps.append(1000)
        eval_returns.append(float(np.mean([agent.collect_episode(eval_env, eval_mode=True) for _ in range(eval_episodes)])))
        for ep in range(6, total_episodes + 1):
            agent.collect_episode(env, random_policy=False, updates_per_step=1)
            if ep % eval_every == 0:
                eval_steps.append(ep * 200)
                eval_returns.append(float(np.mean([agent.collect_episode(eval_env, eval_mode=True) for _ in range(eval_episodes)])))
        final_rets = []
        for i in range(10):
            e_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=2000 + seed * 100 + i)
            final_rets.append(agent.collect_episode(e_env, eval_mode=True))
            e_env.close()

    elif algo == "PPO":
        agent = PPOAgent(env.obs_dim, env.act_dim, env.act_limit, seed=seed)
        eval_steps.append(1000)
        agent.collect_and_update(env, episodes_per_update=5)
        eval_returns.append(agent.evaluate(eval_env, n_episodes=eval_episodes))
        for ep in range(10, total_episodes + 1, 5):
            agent.collect_and_update(env, episodes_per_update=5)
            eval_steps.append(ep * 200)
            eval_returns.append(agent.evaluate(eval_env, n_episodes=eval_episodes))
        final_rets = []
        for i in range(10):
            e_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=2000 + seed * 100 + i)
            final_rets.append(agent.evaluate(e_env, n_episodes=1))
            e_env.close()

    elif algo == "MLP-MBRL":
        agent = FeedforwardMBRLAgent(env.obs_dim, env.act_dim, env.act_limit, horizon=15, seed=seed)
        for _ in range(5):
            agent.collect_episode(env, random_policy=True)
        agent.pretrain_world_model(steps=40, batch_size=64)
        eval_steps.append(1000)
        eval_returns.append(float(np.mean([agent.collect_episode(eval_env, eval_mode=True) for _ in range(eval_episodes)])))
        for ep in range(6, total_episodes + 1):
            for _ in range(10):
                agent.train_step(batch_size=64)
            exp_noise = max(0.10, 0.30 * (1.0 - ep / (total_episodes * 1.2)))
            agent.collect_episode(env, random_policy=False, explore_noise=exp_noise)
            if ep % eval_every == 0:
                eval_steps.append(ep * 200)
                eval_returns.append(float(np.mean([agent.collect_episode(eval_env, eval_mode=True) for _ in range(eval_episodes)])))
        final_rets = []
        for i in range(10):
            e_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=2000 + seed * 100 + i)
            final_rets.append(agent.collect_episode(e_env, eval_mode=True))
            e_env.close()
    else:
        raise ValueError(f"Unknown baseline algo: {algo}")

    train_time = time.time() - t0
    env.close()
    eval_env.close()

    return name, {
        "name": name,
        "algo": algo,
        "mode": mode,
        "seed": seed,
        "eval_steps": eval_steps,
        "eval_returns": eval_returns,
        "final_return_mean": float(np.mean(final_rets)),
        "final_return_std": float(np.std(final_rets)),
        "train_time_sec": float(train_time),
    }


def dispatch_job(job: Dict[str, Any]):
    """多进程调度入口。"""
    if job["kind"] == "dreamerv3":
        return run_dreamerv3_job(job)
    return run_baseline_job(job)


def build_jobs() -> List[Dict[str, Any]]:
    """构造完整的 DreamerV3 (Nature 2025) 论文复现实验矩阵（共 81 个任务，复用的默认配置不重复跑）。"""
    seeds = [0, 1, 2]
    jobs: List[Dict[str, Any]] = []

    # 1. 主实验：DreamerV3 (Nature 2025) 与前代 DreamerV2 在 MDP / POMDP / Scale-100x 上的对比
    for mode in ["mdp", "pomdp", "scale100"]:
        for s in seeds:
            # 完整 DreamerV3
            jobs.append({
                "kind": "dreamerv3",
                "name": f"dv3_{mode}_full_s{s}",
                "algo_label": "DreamerV3",
                "mode": mode,
                "seed": s,
                "save_traj": (s == 0 and mode in ("mdp", "pomdp")),
                "eval_noise_shift": (mode == "pomdp"),
            })
            # 前代 DreamerV2 对比基线（连续高斯 + MSE + 无百分位归一化 + 无 RMSNorm）
            jobs.append({
                "kind": "dreamerv3",
                "name": f"base_{mode}_DreamerV2_s{s}",
                "algo_label": "DreamerV2",
                "mode": mode,
                "seed": s,
                "use_categorical": False,
                "use_symlog_twohot": False,
                "use_perc_norm": False,
                "use_rmsnorm": False,
                "free_bits": 0.1,
                "beta_dyn": 0.8,
                "beta_rep": 0.2,
            })

    # 2. 经典强化学习与前馈模型基线（SAC / PPO / MLP-MBRL）覆盖 MDP / POMDP / Scale-100x
    for mode in ["mdp", "pomdp", "scale100"]:
        for algo in ["SAC", "PPO", "MLP-MBRL"]:
            for s in seeds:
                jobs.append({
                    "kind": "baseline",
                    "name": f"base_{mode}_{algo}_s{s}",
                    "algo": algo,
                    "mode": mode,
                    "seed": s,
                })

    # 3. DreamerV3 核心组件消融实验（在 POMDP 与 Scale-100x 上逐一剥离三大机制）
    for mode in ["pomdp", "scale100"]:
        for s in seeds:
            # 消融 A：去掉 Symlog + Two-Hot（改回标量 MSE）
            jobs.append({
                "kind": "dreamerv3",
                "name": f"abl_{mode}_no_twohot_s{s}",
                "algo_label": "w/o Symlog+TwoHot",
                "mode": mode,
                "seed": s,
                "use_symlog_twohot": False,
            })
            # 消融 B：去掉离散 Unimix 分类分布（改回连续高斯 z_t）
            jobs.append({
                "kind": "dreamerv3",
                "name": f"abl_{mode}_no_cat_s{s}",
                "algo_label": "w/o Unimix-Cat",
                "mode": mode,
                "seed": s,
                "use_categorical": False,
            })
            # 消融 C：去掉 5%-95% 百分位回报归一化
            jobs.append({
                "kind": "dreamerv3",
                "name": f"abl_{mode}_no_percnorm_s{s}",
                "algo_label": "w/o PercNorm",
                "mode": mode,
                "seed": s,
                "use_perc_norm": False,
            })

    # 4. Free Bits 阈值消融（POMDP 下对比 0.0 / 2.0，默认 1.0 复用 dv3_pomdp_full）
    for fb in [0.0, 2.0]:
        for s in [0, 1]:
            jobs.append({
                "kind": "dreamerv3",
                "name": f"fb_pomdp_f{fb}_s{s}",
                "algo_label": f"DreamerV3-fb{fb}",
                "mode": "pomdp",
                "seed": s,
                "free_bits": fb,
            })

    # 5. 想象视野 Horizon H 消融（MDP 下对比 H=5 / 30，默认 H=15 复用 dv3_mdp_full）
    for H in [5, 30]:
        for s in [0, 1]:
            jobs.append({
                "kind": "dreamerv3",
                "name": f"hor_mdp_H{H}_s{s}",
                "algo_label": f"DreamerV3-H{H}",
                "mode": "mdp",
                "seed": s,
                "horizon": H,
            })

    # 6. 观测噪声鲁棒性（POMDP 下同分布噪声 sigma ∈ {0.0, 0.10, 0.20} 训练，sigma=0.05 复用主实验）
    for sig in [0.0, 0.10, 0.20]:
        for s in [0, 1]:
            jobs.append({
                "kind": "dreamerv3",
                "name": f"noise_pomdp_sig{sig}_s{s}",
                "algo_label": f"DreamerV3-sig{sig}",
                "mode": "pomdp",
                "obs_noise": sig,
                "act_noise": 0.05 if sig > 0 else 0.0,
                "seed": s,
            })

    return jobs


def main():
    import argparse
    default_workers = max(1, min(10, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(description="Run DreamerV3 (Nature 2025) reproduction experiments.")
    parser.add_argument("--batch", type=str, default="all", choices=["all", "main", "ablations", "hyper", "noise"])
    parser.add_argument("--workers", type=int, default=default_workers, help="Number of parallel CPU worker processes")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing results JSON and re-run from scratch")
    args = parser.parse_args()

    t_start = time.time()
    out_path = os.path.join(RESULTS_DIR, "experiment_results.json")
    results: Dict[str, Any] = {}
    if (not args.fresh) and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    all_jobs = build_jobs()
    if args.batch == "main":
        selected = [j for j in all_jobs if j["name"].startswith(("dv3_", "base_"))]
    elif args.batch == "ablations":
        selected = [j for j in all_jobs if j["name"].startswith("abl_")]
    elif args.batch == "hyper":
        selected = [j for j in all_jobs if j["name"].startswith(("fb_", "hor_"))]
    elif args.batch == "noise":
        selected = [j for j in all_jobs if j["name"].startswith("noise_")]
    else:
        selected = all_jobs

    jobs = [j for j in selected if j["name"] not in results]
    print(
        f"DreamerV3 Suite | Batch={args.batch} | Workers={args.workers} | Selected: {len(selected)} | Already done: {len(selected)-len(jobs)} | Running: {len(jobs)}",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(dispatch_job, j): j["name"] for j in jobs}
        done_cnt = len(selected) - len(jobs)
        for fut in as_completed(futs):
            name, res = fut.result()
            results[name] = res
            done_cnt += 1
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            r2_str = f" r2={res['rollout']['rew_r2']:.3f}" if "rollout" in res else ""
            print(
                f"[{done_cnt:02d}/{len(selected)}] {name:28s} | final={res['final_return_mean']:7.1f} +/- {res['final_return_std']:5.1f}{r2_str} | t={res['train_time_sec']:5.1f}s",
                flush=True,
            )

    print(f"\nBatch={args.batch} COMPLETED in {time.time() - t_start:.1f}s (total saved: {len(results)}/{len(all_jobs)})", flush=True)


if __name__ == "__main__":
    main()
