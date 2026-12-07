"""
Master experimental reproduction suite for the Dreamer-RSSM World Model paper.

Runs all multi-seed experiments using real PyTorch training on CPU (parallelized
across 2 CPU cores via ProcessPoolExecutor) and stores every metric, learning curve,
open-loop rollout error, control trajectory, and timing benchmark in JSON format:
    /home/antigravity/rssm_world_model/results/experiment_results.json

Experiment Groups:
1. Main Comparison (MDP & POMDP-Pendulum, 3 seeds):
   Dreamer-RSSM vs. MLP-MBRL vs. SAC vs. PPO
2. Architecture Ablation (MDP & POMDP-Pendulum, 3 seeds):
   RSSM (full) vs. Det-RNN (no stochastic z_t) vs. Stoch-SSM (no recurrent h_t)
3. Hyperparameter Ablations (3 seeds):
   - KL Balancing alpha in {0.5, 0.8, 0.95} (on POMDP)
   - Imagination Horizon H in {5, 15, 30} (on MDP)
4. Scalability & Robustness:
   - Open-loop k-step rollout compounding error (k=1..30) & reward R^2
   - Observation noise sensitivity sigma in {0.0, 0.05, 0.10, 0.20} (both matched-noise training & zero-shot shift)
   - Inference latency & training wall-clock time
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
    torch.set_num_threads(1)
    name = job["name"]
    mode = job["mode"]
    seed = job["seed"]
    model_type = job.get("model_type", "rssm")
    kl_balance = job.get("kl_balance", 0.8)
    horizon = job.get("horizon", 15)
    obs_noise = job.get("obs_noise", 0.0 if mode == "mdp" else 0.05)
    act_noise = job.get("act_noise", 0.0 if mode == "mdp" else 0.05)
    total_episodes = job.get("total_episodes", 55)
    seed_episodes = job.get("seed_episodes", 5)
    updates_per_ep = job.get("updates_per_ep", 10)
    eval_every = 5
    eval_episodes = 5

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

    # Seed episodes + world model warm-up
    for _ in range(seed_episodes):
        agent.collect_episode(env, random_policy=True)
    agent.pretrain_world_model(steps=100)

    eval_steps: List[int] = [seed_episodes * 200]
    init_eval = [agent.collect_episode(eval_env, eval_mode=True)[0] for _ in range(eval_episodes)]
    eval_returns: List[float] = [float(np.mean(init_eval))]
    wm_losses, obs_losses, rew_losses, kl_losses = [], [], [], []

    for ep in range(seed_episodes + 1, total_episodes + 1):
        ep_m = None
        for _ in range(updates_per_ep):
            ep_m = agent.train_step()
        # Slightly anneal exploration noise over episodes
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

    # Final evaluation on 10 held-out episodes + capture sample trajectory & inference latency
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

    # Open-loop k-step rollout evaluation (k=1..30) on standardized diverse dynamics + policy trajectories
    probe_eps = []
    for i in range(5):
        pe = make_env(mode=mode, obs_noise_std=obs_noise, act_noise_std=act_noise, seed=5000 + i)
        _, p_data = agent.collect_episode(pe, random_policy=True, eval_mode=True)
        probe_eps.append(p_data)
        pe.close()
    rollout_eval = agent.evaluate_open_loop_rollout(probe_eps + test_eps[:5], context_len=10, rollout_steps=30)

    # If requested, also evaluate zero-shot robustness across observation noise levels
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
        # Save best test episode's true physical states [cos, sin, theta_dot] & actions
        best_idx = int(np.argmax(final_rets))
        res["sample_control_traj"] = {
            "true_states": test_eps[best_idx]["true_states"].tolist(),
            "acts": test_eps[best_idx]["acts"].tolist(),
            "rews": test_eps[best_idx]["rews"].tolist(),
            "return": float(final_rets[best_idx]),
        }
    return name, res


def run_baseline_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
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
    if job["kind"] == "rssm":
        return run_rssm_job(job)
    return run_baseline_job(job)


def build_jobs() -> List[Dict[str, Any]]:
    seeds = [0, 1, 2]
    jobs: List[Dict[str, Any]] = []

    # 1. Core RSSM & Architecture Ablations (RSSM, Det-RNN, Stoch-SSM) on MDP and POMDP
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
                    "save_traj": (mtype == "rssm" and s == 0),
                    "eval_noise_shift": (mtype == "rssm" and mode == "pomdp"),
                })

    # 2. Baselines (SAC, PPO, MLP-MBRL) on MDP and POMDP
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

    # 3. KL Balancing Ablation on POMDP: alpha in {0.5, 0.95} (0.8 reused from arch_pomdp_rssm)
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

    # 4. Horizon Ablation on MDP: H in {5, 30} (15 reused from arch_mdp_rssm)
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

    # 5. Noise-matched training robustness on POMDP: sigma in {0.0, 0.10, 0.20} (0.05 reused)
    for sig in [0.0, 0.10, 0.20]:
        for s in [0, 1]:  # 2 seeds for auxiliary noise sweep to save CPU budget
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
    import argparse
    default_workers = max(1, min(4, os.cpu_count() or 2))
    parser = argparse.ArgumentParser(description="Run RSSM World Model reproduction experiments.")
    parser.add_argument("--batch", type=str, default="all", choices=["all", "mdp", "pomdp", "ablations", "noise"])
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

    jobs = [j for j in selected if j["name"] not in results]
    print(f"Batch={args.batch} | Workers={args.workers} | Selected: {len(selected)} | Already done: {len(selected)-len(jobs)} | Running: {len(jobs)}", flush=True)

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
