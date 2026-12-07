"""
Baseline algorithms for comparative evaluation against Dreamer-RSSM:
1. SAC (Soft Actor-Critic): Off-policy model-free RL baseline.
2. PPO (Proximal Policy Optimization): On-policy model-free RL baseline.
3. MLP-MBRL (Feedforward Single-Step World Model + Imagination Actor-Critic):
   Markov non-recurrent world model baseline without GRU memory h_t or stochastic z_t.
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
    def __init__(self, obs_dim: int, act_dim: int, max_size: int = 50000):
        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.acts = np.zeros((max_size, act_dim), dtype=np.float32)
        self.rews = np.zeros((max_size, 1), dtype=np.float32)
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, d):
        self.obs[self.ptr] = o
        self.acts[self.ptr] = a
        self.rews[self.ptr] = r
        self.next_obs[self.ptr] = o2
        self.dones[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.acts[idx]),
            torch.from_numpy(self.rews[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )


class SACAgent:
    """Standard Soft Actor-Critic (Haarnoja et al., 2018) with twin Q-networks."""

    def __init__(self, obs_dim: int, act_dim: int, act_limit: float = 2.0, hidden_dim: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self.act_limit = act_limit
        self.gamma = 0.99
        self.tau = 0.005
        self.alpha = 0.2

        self.actor = TanhActor(obs_dim, act_dim, hidden_dim, act_limit)
        self.q1 = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=1e-3)
        self.buffer = TransitionBuffer(obs_dim, act_dim)

    def _sample_with_logp(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
        if self.buffer.size < batch_size:
            return
        o, a, r, o2, d = self.buffer.sample(batch_size, self.rng)
        r_scaled = r * 0.1

        with torch.no_grad():
            a2, logp2 = self._sample_with_logp(o2)
            q_next = torch.min(self.q1_t(torch.cat([o2, a2], -1)), self.q2_t(torch.cat([o2, a2], -1)))
            target = r_scaled + self.gamma * (1.0 - d) * (q_next - self.alpha * logp2)

        q1_val = self.q1(torch.cat([o, a], -1))
        q2_val = self.q2(torch.cat([o, a], -1))
        q_loss = F.mse_loss(q1_val, target) + F.mse_loss(q2_val, target)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        a_new, logp_new = self._sample_with_logp(o)
        q_new = torch.min(self.q1(torch.cat([o, a_new], -1)), self.q2(torch.cat([o, a_new], -1)))
        actor_loss = (self.alpha * logp_new - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        with torch.no_grad():
            for tp, p in zip(self.q1_t.parameters(), self.q1.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            for tp, p in zip(self.q2_t.parameters(), self.q2.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o_t = torch.from_numpy(obs).unsqueeze(0)
        a_t, _ = self.actor.sample(o_t, deterministic=deterministic)
        return a_t.squeeze(0).numpy().astype(np.float32)

    def collect_episode(self, env, random_policy: bool = False, updates_per_step: int = 1, eval_mode: bool = False) -> float:
        obs = env.reset()
        ep_ret = 0.0
        for step_i in range(env.max_episode_steps):
            if random_policy:
                act = self.rng.uniform(-self.act_limit, self.act_limit, size=(self.act_dim,)).astype(np.float32)
            else:
                act = self.act(obs, deterministic=eval_mode)
            next_obs, rew, done, _ = env.step(act)
            ep_ret += rew
            if not eval_mode:
                self.buffer.add(obs, act, rew, next_obs, False)
                if not random_policy and (step_i % 2 == 0):
                    for _ in range(updates_per_step):
                        self.train_step(batch_size=64)
            obs = next_obs
            if done:
                break
        return ep_ret


class PPOAgent:
    """Proximal Policy Optimization (Schulman et al., 2017) with GAE."""

    def __init__(self, obs_dim: int, act_dim: int, act_limit: float = 2.0, hidden_dim: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self.act_limit = act_limit
        self.gamma = 0.99
        self.lam = 0.95
        self.clip_eps = 0.2

        self.policy_mean = mlp(obs_dim, act_dim, hidden_dim, layers=2)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.value_net = mlp(obs_dim, 1, hidden_dim, layers=2)

        self.opt = torch.optim.Adam(
            list(self.policy_mean.parameters()) + [self.log_std] + list(self.value_net.parameters()),
            lr=3e-3,
        )

    def _dist(self, obs: torch.Tensor):
        mean = torch.tanh(self.policy_mean(obs)) * self.act_limit
        std = torch.exp(torch.clamp(self.log_std, -3.0, 1.0)).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    @torch.no_grad()
    def evaluate(self, env, n_episodes: int = 5) -> float:
        rets = []
        for _ in range(n_episodes):
            obs = env.reset()
            ep_ret = 0.0
            for _ in range(env.max_episode_steps):
                mean = torch.tanh(self.policy_mean(torch.from_numpy(obs).unsqueeze(0))) * self.act_limit
                act = np.clip(mean.squeeze(0).numpy(), -self.act_limit, self.act_limit)
                obs, rew, done, _ = env.step(act)
                ep_ret += rew
                if done:
                    break
            rets.append(ep_ret)
        return float(np.mean(rets))

    def collect_and_update(self, env, episodes_per_update: int = 5) -> float:
        obs_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], []
        ep_rets = []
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
                next_obs, rew, done, _ = env.step(act_exec)
                e_obs.append(obs)
                e_act.append(a_raw.squeeze(0).numpy())
                e_logp.append(logp.item())
                e_rew.append(rew * 0.1)
                e_val.append(val.item())
                ep_ret += rew
                obs = next_obs
                if done:
                    break
            ep_rets.append(ep_ret)

            with torch.no_grad():
                last_v = self.value_net(torch.from_numpy(obs).unsqueeze(0)).item()
            e_val.append(last_v)
            gae = 0.0
            e_adv = np.zeros(len(e_rew), dtype=np.float32)
            for t in reversed(range(len(e_rew))):
                delta = e_rew[t] + self.gamma * e_val[t + 1] - e_val[t]
                gae = delta + self.gamma * self.lam * gae
                e_adv[t] = gae
            e_ret = e_adv + np.asarray(e_val[:-1], dtype=np.float32)

            obs_buf.extend(e_obs)
            act_buf.extend(e_act)
            logp_buf.extend(e_logp)
            ret_buf.extend(e_ret.tolist())
            adv_buf.extend(e_adv.tolist())

        obs_t = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32))
        act_t = torch.from_numpy(np.asarray(act_buf, dtype=np.float32))
        old_logp_t = torch.from_numpy(np.asarray(logp_buf, dtype=np.float32))
        ret_t = torch.from_numpy(np.asarray(ret_buf, dtype=np.float32))
        adv_t = torch.from_numpy(np.asarray(adv_buf, dtype=np.float32))
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        N = obs_t.shape[0]
        batch_size = 128
        for _ in range(10):
            perm = torch.randperm(N)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                dist = self._dist(obs_t[idx])
                logp = dist.log_prob(act_t[idx]).sum(-1)
                ratio = torch.exp(logp - old_logp_t[idx])
                s1 = ratio * adv_t[idx]
                s2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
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
    Single-step Markov Feedforward Deterministic World Model + Imagination Actor-Critic.
    Predicts delta_o = f(o_t, a_t) and r_t = g(o_t, a_t) directly in observation space
    without recurrent memory h_t or stochastic latent state z_t.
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

        self.dyn_net = mlp(obs_dim + act_dim, obs_dim, hidden_dim, layers=2)
        self.rew_net = mlp(obs_dim + act_dim, 1, hidden_dim, layers=2)
        self.actor = TanhActor(obs_dim, act_dim, hidden_dim, act_limit)
        self.critic = mlp(obs_dim, 1, hidden_dim, layers=2)
        self.target_critic = copy.deepcopy(self.critic)

        self.wm_opt = torch.optim.Adam(list(self.dyn_net.parameters()) + list(self.rew_net.parameters()), lr=2e-3)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=6e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=6e-4)
        self.buffer = TransitionBuffer(obs_dim, act_dim)

    def pretrain_world_model(self, steps: int = 40, batch_size: int = 64) -> None:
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
        H = rewards.shape[0]
        rets = torch.zeros_like(rewards)
        nxt = values[-1]
        for t in reversed(range(H)):
            nxt = rewards[t] + self.gamma * ((1.0 - self.lam) * values[t + 1] + self.lam * nxt)
            rets[t] = nxt
        return rets

    def train_step(self, batch_size: int = 64) -> Dict[str, float]:
        o, a, r, o2, _ = self.buffer.sample(batch_size, self.rng)
        inp = torch.cat([o, a], dim=-1)
        pred_o2 = o + self.dyn_net(inp)
        pred_r = self.rew_net(inp)

        wm_loss = 10.0 * F.mse_loss(pred_o2, o2) + 15.0 * F.mse_loss(pred_r, r * self.reward_scale)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.dyn_net.parameters()) + list(self.rew_net.parameters()), 10.0)
        self.wm_opt.step()

        # Imagination rollout in observation space
        for p in list(self.dyn_net.parameters()) + list(self.rew_net.parameters()) + list(self.target_critic.parameters()):
            p.requires_grad_(False)

        s = o.detach()
        states = [s]
        imag_rews, imag_ents = [], []
        for _ in range(self.horizon):
            act, ent = self.actor.sample(s, deterministic=False)
            sa = torch.cat([s, act], dim=-1)
            r_hat = self.rew_net(sa)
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

        for p in list(self.dyn_net.parameters()) + list(self.rew_net.parameters()) + list(self.target_critic.parameters()):
            p.requires_grad_(True)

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
            next_obs, rew, done, _ = env.step(act)
            ep_ret += rew
            if not eval_mode:
                self.buffer.add(obs, act, rew, next_obs, False)
            obs = next_obs
            if done:
                break
        return ep_ret
