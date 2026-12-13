"""
Dreamer-RSSM 世界模型论文完整实验复现调度主脚本。

【小白导读：这个脚本是干嘛的？】
一篇严谨的强化学习/世界模型论文不能只跑一次实验就下结论（因为随机初始化和环境探索
存在运气成分）。本脚本负责用多个随机种子（seed = 0, 1, 2）在多核 CPU 上并行跑完论文
所需的全部 5 大组实验，并把所有学习曲线、开环预测误差、控制轨迹和耗时数据实时保存到：
    results/experiment_results.json

同时支持**断点续跑**：如果中途停掉，重新运行会自动跳过已经跑完存进 JSON 的任务！

5 大实验组与各自要回答的核心问题：
1. 主对比实验（MDP & POMDP-Pendulum，3 种子）：
   Dreamer-RSSM vs. MLP-MBRL vs. SAC vs. PPO
   -> 回答：“世界模型比传统无模型 RL（SAC/PPO）和普通前馈模型（MLP-MBRL）强多少？”
2. 架构消融实验（MDP & POMDP-Pendulum，3 种子）：
   完整 RSSM vs. 纯确定性 Det-RNN（去掉随机 z_t）vs. 纯随机 Stoch-SSM（去掉循环 h_t）
   -> 回答：“RSSM 为什么非要同时保留 h_t 和 z_t，少一个不行吗？”
3. 超参数敏感性消融（3 种子）：
   - KL 平衡系数 alpha ∈ {0.5, 0.8, 0.95}（在 POMDP 上测试）
   - 想象步长 Horizon H ∈ {5, 15, 30}（在 MDP 上测试）
   -> 回答：“做梦看多远（H）最合适？KL 平衡怎么调最稳？”
4. 开环推演与噪声鲁棒性评估：
   - 1~30 步开环推演复合误差（RMSE）与奖励预测决定系数 R^2
   - 观测噪声敏感性 sigma ∈ {0.0, 0.05, 0.10, 0.20}（对比“同噪声训练”与“零样本噪声偏移”）
   - 单步推理延迟（ms/step）与总训练耗时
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
from rssm import DreamerRSSMAgent, RSSMConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_rssm_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    执行单个 RSSM（或其消融变体 Det-RNN / Stoch-SSM）的完整训练与多维度评估任务。
    返回 (任务名, 结果字典)。
    """
    # 每个子进程限制 PyTorch 只用 1 个 CPU 线程，防止多进程并行时互相抢占核心反而变慢
    torch.set_num_threads(1)

    # 读取该实验任务的配置参数
    name = job["name"]
    mode = job["mode"]
    seed = job["seed"]
    model_type = job.get("model_type", "rssm")
    kl_balance = job.get("kl_balance", 0.8)
    horizon = job.get("horizon", 15)
    obs_noise = job.get("obs_noise", 0.0 if mode == "mdp" else 0.05)
    act_noise = job.get("act_noise", 0.0 if mode == "mdp" else 0.05)
    total_episodes = job.get("total_episodes", 55)  # 总交互回合数（55 * 200 = 11,000 步）
    seed_episodes = job.get("seed_episodes", 5)     # 初期纯随机探索回合数（1,000 步）
    updates_per_ep = job.get("updates_per_ep", 10)  # 每收集 1 局真实数据，在脑内更新 10 次
    eval_every = 5                                  # 每隔 5 个回合评估一次学习曲线
    eval_episodes = 5                               # 每次评估跑 5 局取平均

    t0 = time.time()
    env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=seed)
    eval_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=1000 + seed)

    cfg = RSSMConfig(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        act_limit=env.act_limit,
        model_type=model_type,
        kl_balance=kl_balance,
        horizon=horizon,
    )
    agent = DreamerRSSMAgent(cfg, seed=seed)

    # 1. 随机收集种子回合 + 世界模型预热（Warm-up）
    for _ in range(seed_episodes):
        agent.collect_episode(env, random_policy=True)
    agent.pretrain_world_model(steps=100)

    # 记录 1,000 步（预热刚结束时）的初始评估得分
    eval_steps: List[int] = [seed_episodes * 200]
    init_eval = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(eval_episodes)]
    eval_returns: List[float] = [float(np.mean(init_eval))]
    wm_losses, obs_losses, rew_losses, kl_losses = [], [], [], []

    # 2. 主训练循环：脑内更新 -> 真实交互 -> 定期评估记录学习曲线
    for ep in range(seed_episodes + 1, total_episodes + 1):
        ep_m = None
        for _ in range(updates_per_ep):
            ep_m = agent.train_step()
        # 探索噪声随回合数线性退火（0.30 -> 0.10）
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

    train_time = time.time() - t0

    # 3. 最终评测：在 10 个全新随机种子的测试环境上跑分，并顺便测算单步推理耗时（ms/step）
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

    # 4. 开环 1~30 步推演评估：使用 5 条随机探测轨迹 + 5 条已学策略轨迹，全面检验世界模型动力学精度
    probe_eps = []
    for i in range(5):
        pe = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=5000 + i)
        _, p_data = agent.collect_episode(pe, random_policy=True, eval_mode=True)
        probe_eps.append(p_data)
        pe.close()
    rollout_eval = agent.evaluate_open_loop_rollout(probe_eps + test_eps[:5], context_len=10, rollout_steps=30)

    # 5. 零样本噪声偏移测试（Zero-shot Noise Shift）：
    #    不重新训练模型，直接把在 sigma=0.05 下训好的模型扔进不同噪声强度 {0.0, 0.05, 0.10, 0.20} 中测试泛化性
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
        "algo": f"RSSM-{model_type}",
        "mode": mode,
        "seed": seed,
        "kl_balance": kl_balance,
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
        "train_time_sec": float(train_time),
        "inf_ms_per_step": float(inf_ms_per_step),
        "rollout": rollout_eval,
        "noise_shift": noise_shift,
    }
    if job.get("save_traj", False):
        # 保存表现最好的那一局测试轨迹的真实物理状态 [cos, sin, theta_dot]、动作与奖励，用于绘制图 11 控制过程图
        best_idx = int(np.argmax(final_rets))
        res["sample_control_traj"] = {
            "true_states": test_eps[best_idx]["true_states"].tolist(),
            "acts": test_eps[best_idx]["acts"].tolist(),
            "rews": test_eps[best_idx]["rews"].tolist(),
            "return": float(final_rets[best_idx]),
        }
    return name, res


def run_baseline_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    执行单个基线算法（SAC、PPO 或 MLP-MBRL）的训练与评估任务。
    严格保持与 RSSM 相同的总交互步数（55 回合 = 11,000 步）和评估频率，确保对比绝对公平！
    """
    torch.set_num_threads(1)
    name = job["name"]
    algo = job["algo"]
    mode = job["mode"]
    seed = job["seed"]
    obs_noise = job.get("obs_noise", 0.0 if mode == "mdp" else 0.05)
    act_noise = job.get("act_noise", 0.0 if mode == "mdp" else 0.05)
    total_episodes = job.get("total_episodes", 55)
    eval_every = 5
    eval_episodes = 5

    t0 = time.time()
    env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=seed)
    eval_env = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=1000 + seed)

    eval_steps: List[int] = []
    eval_returns: List[float] = []

    if algo == "SAC":
        # SAC：先随机跑 5 局攒数据，之后每局边交互边更新，每 5 局评估一次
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
        # PPO：在线策略，每收集 5 局（1,000 步）就更新一次网络并立即评估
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
        # MLP-MBRL：与 RSSM 类似，先随机跑 5 局并预热前馈世界模型，随后交替更新和交互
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
    """统一任务分发器（供多进程池 ProcessPoolExecutor 调用）。"""
    if job["kind"] == "rssm":
        return run_rssm_job(job)
    return run_baseline_job(job)


def build_jobs() -> List[Dict[str, Any]]:
    """
    构造论文全部 54 个实验任务清单（通过复用共享配置避免重复计算，如 alpha=0.8 与 H=15 直接复用主实验）。
    """
    seeds = [0, 1, 2]
    jobs: List[Dict[str, Any]] = []

    # 1. 核心 RSSM 与架构消融实验（完整 RSSM、纯确定 Det-RNN、纯随机 Stoch-SSM），覆盖 MDP 与 POMDP
    for mode in ["mdp", "pomdp"]:
        for mtype in ["rssm", "det", "stoch"]:
            for s in seeds:
                jobs.append({
                    "kind": "rssm",
                    "name": f"arch_{mode}_{mtype}_s{s}",
                    "mode": mode,
                    "model_type": mtype,
                    "seed": s,
                    "kl_balance": 0.8,
                    "horizon": 15,
                    "save_traj": (mtype == "rssm" and s == 0),          # 仅保存主模型 seed=0 的详细控制轨迹
                    "eval_noise_shift": (mtype == "rssm" and mode == "pomdp"),  # 在 POMDP 主模型上顺便测零样本噪声偏移
                })

    # 2. 三大对比基线（SAC、PPO、MLP-MBRL），覆盖 MDP 与 POMDP
    for mode in ["mdp", "pomdp"]:
        for algo in ["SAC", "PPO", "MLP-MBRL"]:
            for s in seeds:
                jobs.append({
                    "kind": "baseline",
                    "name": f"base_{mode}_{algo}_s{s}",
                    "algo": algo,
                    "mode": mode,
                    "seed": s,
                })

    # 3. KL 平衡系数 alpha 消融（在 POMDP 上对比 0.5 / 0.8 / 0.95，其中 0.8 直接复用第 1 组结果）
    for alpha in [0.5, 0.95]:
        for s in seeds:
            jobs.append({
                "kind": "rssm",
                "name": f"kl_pomdp_a{alpha}_s{s}",
                "mode": "pomdp",
                "model_type": "rssm",
                "kl_balance": alpha,
                "horizon": 15,
                "seed": s,
            })

    # 4. 想象步长 Horizon H 消融（在 MDP 上对比 H=5 / 15 / 30，其中 H=15 直接复用第 1 组结果）
    for H in [5, 30]:
        for s in seeds:
            jobs.append({
                "kind": "rssm",
                "name": f"hor_mdp_H{H}_s{s}",
                "mode": "mdp",
                "model_type": "rssm",
                "kl_balance": 0.8,
                "horizon": H,
                "seed": s,
            })

    # 5. 同噪声训练鲁棒性测试（POMDP 下分别用 sigma=0.0, 0.10, 0.20 训练，sigma=0.05 复用第 1 组结果）
    for sig in [0.0, 0.10, 0.20]:
        for s in [0, 1]:  # 辅助噪声扫描跑 2 个种子以节省 CPU 算力
            jobs.append({
                "kind": "rssm",
                "name": f"noise_pomdp_sig{sig}_s{s}",
                "mode": "pomdp",
                "model_type": "rssm",
                "kl_balance": 0.8,
                "horizon": 15,
                "obs_noise": sig,
                "act_noise": 0.05 if sig > 0 else 0.0,
                "seed": s,
            })

    return jobs


def main():
    """命令行入口：支持按批次运行（--batch）、指定并发进程数（--workers）和强制重跑（--fresh）。"""
    import argparse
    default_workers = max(1, min(4, os.cpu_count() or 2))
    parser = argparse.ArgumentParser(description="Run RSSM World Model reproduction experiments.")
    parser.add_argument("--batch", type=str, default="all", choices=["all", "mdp", "pomdp", "ablations", "noise"])
    parser.add_argument("--workers", type=int, default=default_workers, help="Number of parallel CPU worker processes")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing results JSON and re-run from scratch")
    args = parser.parse_args()

    t_start = time.time()
    out_path = os.path.join(RESULTS_DIR, "experiment_results.json")

    # 断点续跑逻辑：如果已有结果文件且未指定 --fresh，先读取已完成的实验结果
    results: Dict[str, Any] = {}
    if (not args.fresh) and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    # 根据 --batch 参数筛选本次要跑的实验子集
    all_jobs = build_jobs()
    if args.batch == "mdp":
        selected = [j for j in all_jobs if j["name"].startswith(("arch_mdp_", "base_mdp_"))]
    elif args.batch == "pomdp":
        selected = [j for j in all_jobs if j["name"].startswith(("arch_pomdp_", "base_pomdp_"))]
    elif args.batch == "ablations":
        selected = [j for j in all_jobs if j["name"].startswith(("kl_", "hor_"))]
    elif args.batch == "noise":
        selected = [j for j in all_jobs if j["name"].startswith("noise_")]
    else:
        selected = all_jobs

    # 过滤掉已经完成的任务
    jobs = [j for j in selected if j["name"] not in results]
    print(f"Batch={args.batch} | Workers={args.workers} | Selected: {len(selected)} | Already done: {len(selected)-len(jobs)} | Running: {len(jobs)}", flush=True)

    # 多进程并行执行，每完成一个任务就立刻落盘保存 JSON，防止程序意外中断丢数据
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
                f"[{done_cnt:02d}/{len(selected)}] {name:26s} | final={res['final_return_mean']:7.1f} +/- {res['final_return_std']:5.1f}{r2_str} | t={res['train_time_sec']:5.1f}s",
                flush=True,
            )

    print(f"\nBatch={args.batch} COMPLETED in {time.time() - t_start:.1f}s (total saved: {len(results)}/{len(all_jobs)})", flush=True)


if __name__ == "__main__":
    main()
