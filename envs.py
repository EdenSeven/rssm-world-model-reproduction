"""
Environment wrappers for RSSM World Model experimental reproduction.

Provides two benchmark settings based on Gymnasium Pendulum-v1:
1. MDP Pendulum (`mdp`): Full 3D state observation [cos(theta), sin(theta), theta_dot].
2. POMDP Noisy Pendulum (`pomdp`): Partial observation [cos(theta), sin(theta)] with
   hidden angular velocity, Gaussian observation noise, and mild actuator process noise.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class PendulumBenchmarkEnv:
    """Unified wrapper for MDP and POMDP-Noisy Pendulum control benchmarks."""

    def __init__(
        self,
        mode: str = "mdp",
        obs_noise_std: float = 0.05,
        act_noise_std: float = 0.05,
        seed: int = 0,
    ):
        assert mode in ("mdp", "pomdp"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.obs_noise_std = float(obs_noise_std) if mode == "pomdp" else float(obs_noise_std)
        self.act_noise_std = float(act_noise_std) if mode == "pomdp" else 0.0
        self.env = gym.make("Pendulum-v1")
        self.rng = np.random.default_rng(seed)
        self._seed = seed

        self.obs_dim = 3 if mode == "mdp" else 2
        self.act_dim = 1
        self.act_limit = float(self.env.action_space.high[0])
        self.max_episode_steps = 200

    def _process_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        if self.mode == "pomdp":
            obs = raw_obs[:2].astype(np.float32).copy()
        else:
            obs = raw_obs.astype(np.float32).copy()
            obs[2] = obs[2] / 8.0  # normalize angular velocity from [-8, 8] to [-1, 1]
        if self.obs_noise_std > 0.0:
            obs = obs + self.rng.normal(0.0, self.obs_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            raw_obs, _ = self.env.reset(seed=seed)
            self.rng = np.random.default_rng(seed)
        else:
            raw_obs, _ = self.env.reset()
        return self._process_obs(raw_obs)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        act = np.asarray(action, dtype=np.float32).reshape(self.act_dim)
        act_exec = act.copy()
        if self.act_noise_std > 0.0:
            act_exec = act_exec + self.rng.normal(0.0, self.act_noise_std, size=act_exec.shape).astype(np.float32)
        act_exec = np.clip(act_exec, -self.act_limit, self.act_limit)

        raw_obs, reward, terminated, truncated, info = self.env.step(act_exec)
        done = bool(terminated or truncated)
        info = dict(info)
        info["true_state"] = raw_obs.astype(np.float32)
        return self._process_obs(raw_obs), float(reward), done, info

    def close(self) -> None:
        self.env.close()


def make_env(
    mode: str = "mdp",
    obs_noise_std: float | None = None,
    act_noise_std: float | None = None,
    seed: int = 0,
) -> PendulumBenchmarkEnv:
    """Factory helper with sensible defaults for MDP vs POMDP."""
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
