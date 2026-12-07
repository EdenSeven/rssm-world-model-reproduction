"""
PyTorch Reproduction of Dreamer-RSSM World Model.

Implements:
- Recurrent State-Space Model (RSSM) with:
    * Full RSSM (`rssm`): deterministic GRU path h_t + stochastic latent state z_t
    * Deterministic ablation (`det`): deterministic GRU path only (no stochastic z_t)
    * Stochastic SSM ablation (`stoch`): first-order Markov stochastic transition only (no recurrent h_t)
- DreamerV2-style KL Balancing (alpha) with Free Nats
- Latent Imagination Actor-Critic with lambda-returns (V_lambda), reparameterized
  gradients through the learned world model, and EMA target critic.
- Open-loop k-step rollout evaluation metrics (MSE, RMSE, reward R^2).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RSSMConfig:
    obs_dim: int = 3
    act_dim: int = 1
    act_limit: float = 2.0
    deter_dim: int = 48
    stoch_dim: int = 12
    hidden_dim: int = 48
    model_type: str = "rssm"  # "rssm" | "det" | "stoch"
    kl_balance: float = 0.8
    kl_scale: float = 0.10
    obs_weight: float = 8.0
    rew_weight: float = 10.0
    free_nats: float = 0.1
    horizon: int = 15
    gamma: float = 0.99
    lam: float = 0.95
    wm_lr: float = 1.5e-3
    actor_lr: float = 1.0e-3
    critic_lr: float = 1.5e-3
    actor_entropy_scale: float = 1.5e-3
    grad_clip: float = 10.0
    target_tau: float = 0.04
    ac_steps_per_wm: int = 2
    batch_size: int = 20
    seq_len: int = 20
    imag_batch: int = 40
    reward_scale: float = 0.1  # normalize Pendulum rewards (~[-16, 0]) to ~[-1.6, 0]


class EpisodeReplayBuffer:
    """Stores complete episodes for sequence sampling in world model training."""

    def __init__(self, obs_dim: int, act_dim: int, max_episodes: int = 500):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_episodes = max_episodes
        self.episodes: List[Dict[str, np.ndarray]] = []

    def add_episode(
        self,
        obs: np.ndarray,
        acts: np.ndarray,
        rews: np.ndarray,
    ) -> None:
        # obs: (T, obs_dim), acts: (T, act_dim) where acts[t] is action executed AFTER obs[t]
        # To align RSSM transition h_t = f(h_{t-1}, z_{t-1}, a_{t-1}) -> o_t, r_t:
        # We store prev_acts[t] = a_{t-1} (with prev_acts[0] = 0), and rews[t] = r_t received upon reaching o_t
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(
            {
                "obs": np.asarray(obs, dtype=np.float32),
                "acts": np.asarray(acts, dtype=np.float32),
                "rews": np.asarray(rews, dtype=np.float32),
            }
        )

    def __len__(self) -> int:
        return len(self.episodes)

    def sample_sequences(
        self, batch_size: int, seq_len: int, rng: np.random.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_eps = len(self.episodes)
        obs_b = np.zeros((batch_size, seq_len, self.obs_dim), dtype=np.float32)
        act_b = np.zeros((batch_size, seq_len, self.act_dim), dtype=np.float32)
        rew_b = np.zeros((batch_size, seq_len, 1), dtype=np.float32)

        for i in range(batch_size):
            ep = self.episodes[int(rng.integers(0, n_eps))]
            T = ep["obs"].shape[0]
            start = int(rng.integers(0, max(1, T - seq_len + 1)))
            end = start + seq_len
            obs_b[i] = ep["obs"][start:end]
            act_b[i] = ep["acts"][start:end]
            rew_b[i, :, 0] = ep["rews"][start:end]

        return (
            torch.from_numpy(obs_b),
            torch.from_numpy(act_b),
            torch.from_numpy(rew_b),
        )


def mlp(in_dim: int, out_dim: int, hidden_dim: int, layers: int = 2) -> nn.Sequential:
    mods: List[nn.Module] = []
    d = in_dim
    for _ in range(layers):
        mods.append(nn.Linear(d, hidden_dim))
        mods.append(nn.ELU())
        d = hidden_dim
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class RSSMWorldModel(nn.Module):
    """Recurrent State-Space Model (with ablations for det-only and stoch-only)."""

    def __init__(self, cfg: RSSMConfig):
        super().__init__()
        self.cfg = cfg
        self.model_type = cfg.model_type
        self.deter_dim = cfg.deter_dim
        self.stoch_dim = cfg.stoch_dim
        self.feat_dim = cfg.deter_dim + cfg.stoch_dim

        # Observation encoder
        self.encoder = mlp(cfg.obs_dim, cfg.hidden_dim, cfg.hidden_dim, layers=1)

        # Deterministic recurrent transition: h_t = GRU(MLP([z_{t-1}, a_{t-1}]), h_{t-1})
        self.pre_gru = nn.Sequential(
            nn.Linear(cfg.stoch_dim + cfg.act_dim, cfg.hidden_dim),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.deter_dim)

        # Prior network:
        #   rssm:  p(z_t | h_t)
        #   stoch: p(z_t | z_{t-1}, a_{t-1}) (no recurrent memory h_t)
        if cfg.model_type == "stoch":
            self.prior_net = mlp(cfg.stoch_dim + cfg.act_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=2)
            self.post_net = mlp(cfg.stoch_dim + cfg.act_dim + cfg.hidden_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=2)
        else:
            self.prior_net = mlp(cfg.deter_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=1)
            self.post_net = mlp(cfg.deter_dim + cfg.hidden_dim, 2 * cfg.stoch_dim, cfg.hidden_dim, layers=1)

        # Observation decoder & Reward predictor from feature [h_t, z_t]
        self.obs_decoder = mlp(self.feat_dim, cfg.obs_dim, cfg.hidden_dim, layers=2)
        self.rew_predictor = mlp(self.feat_dim, 1, cfg.hidden_dim, layers=2)

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.deter_dim, device=device)
        z = torch.zeros(batch_size, self.stoch_dim, device=device)
        return h, z

    def _split_dist(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        std = F.softplus(raw_std) + 0.1
        std = torch.clamp(std, 0.1, 2.0)
        return mean, std

    def _sample(self, mean: torch.Tensor, std: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mean
        return mean + std * torch.randn_like(std)

    def get_feat(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, z], dim=-1)

    def img_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single prior transition step (imagination)."""
        if self.model_type == "rssm":
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean, prior_std = self._split_dist(self.prior_net(h))
            z = self._sample(prior_mean, prior_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std

        elif self.model_type == "det":
            # Pure deterministic RNN: stochastic state z is zeroed out
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean = torch.zeros_like(prev_z)
            prior_std = torch.ones_like(prev_z)
            z = torch.zeros_like(prev_z)
            return h, z, prior_mean, prior_std

        elif self.model_type == "stoch":
            # Pure first-order Markov stochastic SSM: recurrent state h is zeroed out
            h = torch.zeros_like(prev_h)
            prior_mean, prior_std = self._split_dist(
                self.prior_net(torch.cat([prev_z, prev_a], dim=-1))
            )
            z = self._sample(prior_mean, prior_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def obs_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single posterior filtering step given observation o_t."""
        emb = self.encoder(obs)

        if self.model_type == "rssm":
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean, prior_std = self._split_dist(self.prior_net(h))
            post_mean, post_std = self._split_dist(self.post_net(torch.cat([h, emb], dim=-1)))
            z = self._sample(post_mean, post_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std, post_mean, post_std

        elif self.model_type == "det":
            # In deterministic RNN filtering, fuse observation embedding into a deterministic latent projection
            # Wait: to be a fair deterministic RNN world model, during observation filtering it still needs
            # to assimilate o_t into state! We map [h, emb] -> deterministic z (no sampling noise, no KL),
            # while during open-loop imagination prior_net(h) predicts z deterministically!
            x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
            h = self.gru(x, prev_h)
            prior_mean, _ = self._split_dist(self.prior_net(h))
            post_mean, _ = self._split_dist(self.post_net(torch.cat([h, emb], dim=-1)))
            prior_std = torch.ones_like(prior_mean)
            post_std = torch.ones_like(post_mean)
            # In deterministic mode, z = post_mean (no stochastic sampling)
            return h, post_mean, prior_mean, prior_std, post_mean, post_std

        elif self.model_type == "stoch":
            h = torch.zeros_like(prev_h)
            inp = torch.cat([prev_z, prev_a], dim=-1)
            prior_mean, prior_std = self._split_dist(self.prior_net(inp))
            post_mean, post_std = self._split_dist(self.post_net(torch.cat([inp, emb], dim=-1)))
            z = self._sample(post_mean, post_std, deterministic=deterministic)
            return h, z, prior_mean, prior_std, post_mean, post_std

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def img_step_det_override(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic imagination step for `det` ablation (uses prior_mean without noise)."""
        x = self.pre_gru(torch.cat([prev_z, prev_a], dim=-1))
        h = self.gru(x, prev_h)
        prior_mean, _ = self._split_dist(self.prior_net(h))
        return h, prior_mean, prior_mean, torch.ones_like(prior_mean)

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_a: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.model_type == "det":
            h, z, _, _ = self.img_step_det_override(prev_h, prev_z, prev_a)
            return h, z
        h, z, _, _ = self.img_step(prev_h, prev_z, prev_a, deterministic=deterministic)
        return h, z

    def observe_sequence(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Unroll posterior & prior over a batch of sequences (B, T, D)."""
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        h, z = self.init_state(B, device)

        hs, zs = [], []
        prior_means, prior_stds = [], []
        post_means, post_stds = [], []

        for t in range(T):
            # prev_a at t=0 is zero vector; at t>0 is act_seq[:, t-1]
            prev_a = torch.zeros(B, self.cfg.act_dim, device=device) if t == 0 else act_seq[:, t - 1]
            h, z, pm, ps, qm, qs = self.obs_step(h, z, prev_a, obs_seq[:, t])
            hs.append(h)
            zs.append(z)
            prior_means.append(pm)
            prior_stds.append(ps)
            post_means.append(qm)
            post_stds.append(qs)

        return {
            "h": torch.stack(hs, dim=1),
            "z": torch.stack(zs, dim=1),
            "prior_mean": torch.stack(prior_means, dim=1),
            "prior_std": torch.stack(prior_stds, dim=1),
            "post_mean": torch.stack(post_means, dim=1),
            "post_std": torch.stack(post_stds, dim=1),
        }

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
        out = self.observe_sequence(obs_seq, act_seq)
        feats = self.get_feat(out["h"], out["z"])

        obs_pred = self.obs_decoder(feats)
        rew_pred = self.rew_predictor(feats)

        # Skip t=0 for prior alignment since prev_a=0 is unconditioned start
        obs_loss = F.mse_loss(obs_pred, obs_seq, reduction="none").sum(dim=-1).mean()
        rew_loss = F.mse_loss(rew_pred, rew_seq * self.cfg.reward_scale, reduction="none").sum(dim=-1).mean()

        if self.model_type == "det":
            # Deterministic transition consistency loss between post_mean and prior_mean
            kl_loss = F.mse_loss(out["prior_mean"][:, 1:], out["post_mean"][:, 1:].detach())
            raw_kl = kl_loss.item()
            total_loss = (
                self.cfg.obs_weight * obs_loss
                + self.cfg.rew_weight * rew_loss
                + 2.0 * kl_loss
            )
        else:
            q_m, q_s = out["post_mean"][:, 1:], out["post_std"][:, 1:]
            p_m, p_s = out["prior_mean"][:, 1:], out["prior_std"][:, 1:]

            def gaussian_kl(m1, s1, m2, s2):
                var1, var2 = s1.pow(2), s2.pow(2)
                return (torch.log(s2 / s1) + (var1 + (m1 - m2).pow(2)) / (2.0 * var2) - 0.5).sum(dim=-1)

            alpha = self.cfg.kl_balance
            kl_dyn = gaussian_kl(q_m.detach(), q_s.detach(), p_m, p_s)
            kl_rep = gaussian_kl(q_m, q_s, p_m.detach(), p_s.detach())

            kl_dyn_clipped = torch.clamp(kl_dyn, min=self.cfg.free_nats).mean()
            kl_rep_clipped = torch.clamp(kl_rep, min=self.cfg.free_nats).mean()
            kl_loss = alpha * kl_dyn_clipped + (1.0 - alpha) * kl_rep_clipped
            raw_kl = kl_dyn.mean().item()
            total_loss = (
                self.cfg.obs_weight * obs_loss
                + self.cfg.rew_weight * rew_loss
                + self.cfg.kl_scale * kl_loss
            )

        metrics = {
            "wm_loss": float(total_loss.item()),
            "obs_loss": float(obs_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "kl_loss": float(raw_kl),
        }
        return total_loss, metrics, out


class TanhActor(nn.Module):
    """Continuous Tanh-squashed Gaussian policy acting on RSSM latent features."""

    def __init__(self, feat_dim: int, act_dim: int, hidden_dim: int, act_limit: float):
        super().__init__()
        self.net = mlp(feat_dim, 2 * act_dim, hidden_dim, layers=2)
        self.act_limit = act_limit

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = torch.chunk(self.net(feat), 2, dim=-1)
        log_std = torch.clamp(log_std, -4.0, 1.0)
        std = torch.exp(log_std)
        return mean, std

    def sample(self, feat: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(feat)
        if deterministic:
            act = torch.tanh(mean) * self.act_limit
            return act, torch.zeros_like(act[:, :1])
        eps = torch.randn_like(std)
        pre_tanh = mean + std * eps
        y = torch.tanh(pre_tanh)
        act = y * self.act_limit
        # Approximate entropy (Gaussian entropy + tanh Jacobian correction)
        log_prob = (
            -0.5 * (((pre_tanh - mean) / (std + 1e-6)).pow(2) + 2.0 * torch.log(std + 1e-6) + np.log(2.0 * np.pi))
            - torch.log(1.0 - y.pow(2) + 1e-6)
        ).sum(dim=-1, keepdim=True)
        entropy = -log_prob
        return act, entropy


class DreamerRSSMAgent:
    """Complete Dreamer-RSSM agent combining world model learning and latent imagination."""

    def __init__(self, cfg: RSSMConfig, seed: int = 0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cpu")

        self.wm = RSSMWorldModel(cfg).to(self.device)
        self.actor = TanhActor(self.wm.feat_dim, cfg.act_dim, cfg.hidden_dim, cfg.act_limit).to(self.device)
        self.critic = mlp(self.wm.feat_dim, 1, cfg.hidden_dim, layers=2).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)

        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.buffer = EpisodeReplayBuffer(cfg.obs_dim, cfg.act_dim)

    def _compute_lambda_returns(
        self, rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
    ) -> torch.Tensor:
        """
        rewards: (H, B, 1)
        values:  (H+1, B, 1) where values[0]..values[H] correspond to states 0..H
        Returns lambda targets of shape (H, B, 1) for states 0..H-1.
        """
        H = rewards.shape[0]
        returns = torch.zeros_like(rewards)
        next_val = values[-1]
        for t in reversed(range(H)):
            next_val = rewards[t] + gamma * ((1.0 - lam) * values[t + 1] + lam * next_val)
            returns[t] = next_val
        return returns

    def pretrain_world_model(self, steps: int = 40) -> Dict[str, float]:
        """Warm-up the RSSM world model on initial replay trajectories before policy imagination."""
        last_m: Dict[str, float] = {}
        for _ in range(steps):
            obs_seq, act_seq, rew_seq = self.buffer.sample_sequences(
                self.cfg.batch_size, self.cfg.seq_len, self.rng
            )
            wm_loss, last_m, _ = self.wm.compute_loss(
                obs_seq.to(self.device), act_seq.to(self.device), rew_seq.to(self.device)
            )
            self.wm_opt.zero_grad()
            wm_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
            self.wm_opt.step()
        return last_m

    def train_step(self) -> Dict[str, float]:
        obs_seq, act_seq, rew_seq = self.buffer.sample_sequences(
            self.cfg.batch_size, self.cfg.seq_len, self.rng
        )
        obs_seq = obs_seq.to(self.device)
        act_seq = act_seq.to(self.device)
        rew_seq = rew_seq.to(self.device)

        # 1. Update World Model
        wm_loss, wm_metrics, post_out = self.wm.compute_loss(obs_seq, act_seq, rew_seq)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
        self.wm_opt.step()

        # 2. Latent Imagination Rollout for Actor-Critic (multiple imagination updates per WM step)
        h_pool = post_out["h"][:, 4:-1].reshape(-1, self.cfg.deter_dim).detach()
        z_pool = post_out["z"][:, 4:-1].reshape(-1, self.cfg.stoch_dim).detach()
        n_starts = min(self.cfg.imag_batch, h_pool.shape[0])
        discounts = (self.cfg.gamma ** torch.arange(self.cfg.horizon, dtype=torch.float32)).view(-1, 1, 1)

        actor_loss_val, critic_loss_val = 0.0, 0.0
        for _ in range(self.cfg.ac_steps_per_wm):
            idx = torch.randperm(h_pool.shape[0])[:n_starts]
            h = h_pool[idx]
            z = z_pool[idx]

            # Freeze WM & target critic params during actor imagination backprop
            for p in self.wm.parameters():
                p.requires_grad_(False)
            for p in self.target_critic.parameters():
                p.requires_grad_(False)

            imag_feats = [self.wm.get_feat(h, z)]
            imag_entropies = []
            for _ in range(self.cfg.horizon):
                feat = imag_feats[-1]
                a, ent = self.actor.sample(feat, deterministic=False)
                h, z = self.wm.imagine_step(h, z, a, deterministic=False)
                imag_feats.append(self.wm.get_feat(h, z))
                imag_entropies.append(ent)

            imag_feats_t = torch.stack(imag_feats, dim=0)  # (H+1, N, F)
            imag_entropies_t = torch.stack(imag_entropies, dim=0)  # (H, N, 1)
            imag_rews = self.wm.rew_predictor(imag_feats_t[1:])  # (H, N, 1)
            imag_vals_for_actor = self.target_critic(imag_feats_t)

            lambda_rets = self._compute_lambda_returns(
                imag_rews, imag_vals_for_actor, self.cfg.gamma, self.cfg.lam
            )
            actor_loss = -(discounts * (lambda_rets + self.cfg.actor_entropy_scale * imag_entropies_t)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            self.actor_opt.step()

            for p in self.wm.parameters():
                p.requires_grad_(True)
            for p in self.target_critic.parameters():
                p.requires_grad_(True)

            # 3. Critic loss on detached imagined trajectories
            pred_vals = self.critic(imag_feats_t[:-1].detach())
            critic_targets = lambda_rets.detach()
            critic_loss = (discounts * F.mse_loss(pred_vals, critic_targets, reduction="none")).mean()

            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
            self.critic_opt.step()

            # EMA update target critic
            with torch.no_grad():
                tau = self.cfg.target_tau
                for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

            actor_loss_val = float(actor_loss.item())
            critic_loss_val = float(critic_loss.item())

        wm_metrics["actor_loss"] = actor_loss_val
        wm_metrics["critic_loss"] = critic_loss_val
        return wm_metrics

    @torch.no_grad()
    def collect_episode(
        self, env, random_policy: bool = False, explore_noise: float = 0.25, eval_mode: bool = False
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        obs = env.reset()
        h, z = self.wm.init_state(1, self.device)
        prev_a = torch.zeros(1, self.cfg.act_dim, device=self.device)

        obs_list, act_list, rew_list = [], [], []
        true_states = []
        ep_ret = 0.0

        for _ in range(env.max_episode_steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            h, z, _, _, _, _ = self.wm.obs_step(h, z, prev_a, obs_t, deterministic=eval_mode)
            feat = self.wm.get_feat(h, z)

            if random_policy:
                act = self.rng.uniform(-self.cfg.act_limit, self.cfg.act_limit, size=(self.cfg.act_dim,)).astype(np.float32)
            else:
                a_t, _ = self.actor.sample(feat, deterministic=eval_mode)
                act = a_t.squeeze(0).numpy().astype(np.float32)
                if not eval_mode and explore_noise > 0.0:
                    act = np.clip(
                        act + self.rng.normal(0.0, explore_noise, size=act.shape).astype(np.float32),
                        -self.cfg.act_limit,
                        self.cfg.act_limit,
                    )

            next_obs, rew, done, info = env.step(act)
            obs_list.append(obs)
            act_list.append(act)
            rew_list.append(rew)
            true_states.append(info["true_state"])
            ep_ret += rew

            prev_a = torch.from_numpy(act).unsqueeze(0)
            obs = next_obs
            if done:
                break

        # Note alignment: in Pendulum, reward r_t is function of (s_t, a_t), so aligning
        # obs_seq[t] with rew_seq[t] (or next state) is consistent. Actually in Pendulum-v1,
        # r_t = -(theta_t^2 + 0.1*theta_dot_t^2 + 0.001*a_t^2), which depends primarily on obs_t!
        # Let's store r_t alongside obs_t so rew_predictor(h_t, z_t) predicts r_t directly!
        ep_data = {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "acts": np.asarray(act_list, dtype=np.float32),
            "rews": np.asarray(rew_list, dtype=np.float32),
            "true_states": np.asarray(true_states, dtype=np.float32),
        }
        if not eval_mode:
            self.buffer.add_episode(ep_data["obs"], ep_data["acts"], ep_data["rews"])
        return ep_ret, ep_data

    @torch.no_grad()
    def evaluate_open_loop_rollout(
        self,
        episodes: List[Dict[str, np.ndarray]],
        context_len: int = 10,
        rollout_steps: int = 30,
    ) -> Dict[str, object]:
        """
        Evaluate open-loop imagination accuracy:
        Condition on `context_len` real observations, then roll out purely in latent
        prior space for `rollout_steps` given ground-truth actions, comparing decoded
        observations & rewards against ground truth.
        """
        obs_se_by_step = []
        rew_preds_all, rew_trues_all = [], []
        sample_true, sample_pred = None, None
        sample_rew_true, sample_rew_pred = None, None

        for ep_idx, ep in enumerate(episodes):
            obs = torch.from_numpy(ep["obs"]).unsqueeze(0)  # (1, T, D)
            acts = torch.from_numpy(ep["acts"]).unsqueeze(0)
            rews = ep["rews"]
            T = obs.shape[1]
            # Evaluate on multiple non-overlapping windows per episode
            for start in range(0, T - context_len - rollout_steps, 40):
                h, z = self.wm.init_state(1, self.device)
                # Context filtering phase
                for t in range(context_len):
                    prev_a = torch.zeros(1, self.cfg.act_dim) if t == 0 else acts[:, start + t - 1]
                    h, z, _, _, _, _ = self.wm.obs_step(h, z, prev_a, obs[:, start + t], deterministic=True)

                # Open-loop imagination phase
                pred_obs_seq = []
                pred_rew_seq = []
                true_obs_seq = ep["obs"][start + context_len : start + context_len + rollout_steps]
                true_rew_seq = rews[start + context_len : start + context_len + rollout_steps]

                for k in range(rollout_steps):
                    prev_a = acts[:, start + context_len + k - 1]
                    h, z = self.wm.imagine_step(h, z, prev_a, deterministic=True)
                    feat = self.wm.get_feat(h, z)
                    o_hat = self.wm.obs_decoder(feat).squeeze(0).numpy()
                    r_hat = float(self.wm.rew_predictor(feat).item()) / self.cfg.reward_scale
                    pred_obs_seq.append(o_hat)
                    pred_rew_seq.append(r_hat)

                pred_obs_arr = np.asarray(pred_obs_seq, dtype=np.float32)
                pred_rew_arr = np.asarray(pred_rew_seq, dtype=np.float32)

                se = np.mean((pred_obs_arr - true_obs_seq) ** 2, axis=-1)  # (rollout_steps,)
                obs_se_by_step.append(se)
                rew_preds_all.append(pred_rew_arr)
                rew_trues_all.append(true_rew_seq)

                if sample_true is None and ep_idx == 0:
                    sample_true = true_obs_seq.copy()
                    sample_pred = pred_obs_arr.copy()
                    sample_rew_true = true_rew_seq.copy()
                    sample_rew_pred = pred_rew_arr.copy()

        mse_curve = np.mean(obs_se_by_step, axis=0)
        rmse_curve = np.sqrt(mse_curve)
        rp_arr = np.asarray(rew_preds_all)  # (N_win, rollout_steps)
        rt_arr = np.asarray(rew_trues_all)

        def calc_r2_mae(rt_sub, rp_sub):
            rt_f, rp_f = rt_sub.reshape(-1), rp_sub.reshape(-1)
            ss_res = np.sum((rt_f - rp_f) ** 2)
            ss_tot = np.sum((rt_f - np.mean(rt_f)) ** 2) + 1e-8
            return float(1.0 - ss_res / ss_tot), float(np.mean(np.abs(rt_f - rp_f)))

        rew_r2_15, rew_mae_15 = calc_r2_mae(rt_arr[:, :15], rp_arr[:, :15])
        rew_r2_30, rew_mae_30 = calc_r2_mae(rt_arr, rp_arr)

        return {
            "mse_curve": mse_curve.tolist(),
            "rmse_curve": rmse_curve.tolist(),
            "rew_r2": rew_r2_15,
            "rew_mae": rew_mae_15,
            "rew_r2_30": rew_r2_30,
            "rew_mae_30": rew_mae_30,
            "sample_true_obs": sample_true.tolist() if sample_true is not None else [],
            "sample_pred_obs": sample_pred.tolist() if sample_pred is not None else [],
            "sample_true_rew": sample_rew_true.tolist() if sample_rew_true is not None else [],
            "sample_pred_rew": sample_rew_pred.tolist() if sample_rew_pred is not None else [],
        }
