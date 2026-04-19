#!/usr/bin/env python3
"""PPO training for CrashOptimizer AI."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import random
import time
import numpy as np
import torch
import torch.nn as nn
from model import ActorCritic
from env import CrashEnv

# ── Hyperparameters ──────────────────────────────────────────────────────────
N_ENVS        = 32
N_STEPS       = 64          # rollout steps per env per update
TOTAL_STEPS   = 1_000_000
BATCH_SIZE    = 256
N_EPOCHS      = 8
LR            = 3e-4
GAMMA         = 0.99
GAE_LAMBDA    = 0.95
CLIP_EPS      = 0.2
ENT_COEF      = 0.02
VF_COEF       = 0.5
MAX_GRAD_NORM = 0.5
LOG_EVERY     = 100         # updates between log lines
SAVE_EVERY    = 500
MODEL_PATH    = os.path.join(os.path.dirname(__file__), 'model.pt')

# ─────────────────────────────────────────────────────────────────────────────

def train():
    envs = [CrashEnv() for _ in range(N_ENVS)]
    env0 = envs[0]
    model = ActorCritic(env0.n_obs, env0.n_actions)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-5)

    rng = random.Random()
    obs   = np.array([env.reset(seed=rng.randint(0, 10**9))[0] for env in envs])
    masks = np.array([env.action_masks() for env in envs])

    n_updates = TOTAL_STEPS // (N_ENVS * N_STEPS)
    # reward is real_score ∈ [0, 1]; track as percentage for readability
    ep_real_scores: list[float] = []
    t0 = time.time()

    print(f"Training PPO for {TOTAL_STEPS:,} steps  ({n_updates} updates)")
    print(f"  envs={N_ENVS}  steps/update={N_STEPS}  batch={BATCH_SIZE}  epochs={N_EPOCHS}")
    print(f"  obs_dim={env0.n_obs}  n_actions={env0.n_actions}")
    print(f"  model → {MODEL_PATH}\n")

    for update in range(1, n_updates + 1):

        # ── Collect rollout ──────────────────────────────────────────────────
        b_obs   = np.empty((N_STEPS, N_ENVS, env0.n_obs),     dtype=np.float32)
        b_mask  = np.empty((N_STEPS, N_ENVS, env0.n_actions), dtype=bool)
        b_act   = np.empty((N_STEPS, N_ENVS),                 dtype=np.int64)
        b_logp  = np.empty((N_STEPS, N_ENVS),                 dtype=np.float32)
        b_val   = np.empty((N_STEPS, N_ENVS),                 dtype=np.float32)
        b_rew   = np.zeros((N_STEPS, N_ENVS),                 dtype=np.float32)
        b_done  = np.zeros((N_STEPS, N_ENVS),                 dtype=np.float32)

        for t in range(N_STEPS):
            b_obs[t]  = obs
            b_mask[t] = masks

            obs_t  = torch.FloatTensor(obs)
            mask_t = torch.BoolTensor(masks)

            with torch.no_grad():
                logits, vals = model(obs_t)
                logits = logits.masked_fill(~mask_t, float('-inf'))
                dist   = torch.distributions.Categorical(logits=logits)
                acts   = dist.sample()
                logps  = dist.log_prob(acts)

            b_act[t]  = acts.numpy()
            b_logp[t] = logps.numpy()
            b_val[t]  = vals.numpy()

            new_obs   = np.empty_like(obs)
            new_masks = np.empty_like(masks)

            for i, (env, a) in enumerate(zip(envs, b_act[t])):
                next_obs, reward, done, _ = env.step(int(a))
                b_rew[t, i]  = reward
                b_done[t, i] = float(done)
                if done:
                    ep_real_scores.append(reward)   # real_score ∈ [0, 1]
                    next_obs, _ = env.reset(seed=rng.randint(0, 10**9))
                new_obs[i]   = next_obs
                new_masks[i] = env.action_masks()

            obs   = new_obs
            masks = new_masks

        # ── GAE advantages ───────────────────────────────────────────────────
        with torch.no_grad():
            next_vals = model(torch.FloatTensor(obs))[1].numpy()

        adv = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        gae = np.zeros(N_ENVS,            dtype=np.float32)

        for t in reversed(range(N_STEPS)):
            nv    = (next_vals if t == N_STEPS - 1 else b_val[t + 1]) * (1 - b_done[t])
            delta = b_rew[t] + GAMMA * nv - b_val[t]
            gae   = delta + GAMMA * GAE_LAMBDA * (1 - b_done[t]) * gae
            adv[t] = gae

        ret = adv + b_val

        # ── Flatten ──────────────────────────────────────────────────────────
        N = N_STEPS * N_ENVS
        t_obs  = torch.FloatTensor(b_obs.reshape(N, env0.n_obs))
        t_mask = torch.BoolTensor(b_mask.reshape(N, env0.n_actions))
        t_act  = torch.LongTensor(b_act.flatten())
        t_logp = torch.FloatTensor(b_logp.flatten())
        t_ret  = torch.FloatTensor(ret.flatten())
        t_adv  = torch.FloatTensor(adv.flatten())
        t_adv  = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

        # ── PPO epochs ───────────────────────────────────────────────────────
        for _ in range(N_EPOCHS):
            perm = torch.randperm(N)
            for start in range(0, N, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]

                logits, new_vals = model(t_obs[idx])
                logits = logits.masked_fill(~t_mask[idx], float('-inf'))
                dist   = torch.distributions.Categorical(logits=logits)
                new_logps = dist.log_prob(t_act[idx])
                entropy   = dist.entropy().mean()

                ratio = (new_logps - t_logp[idx]).exp()
                adv_b = t_adv[idx]
                pg    = torch.max(
                    -adv_b * ratio,
                    -adv_b * ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS),
                ).mean()
                vf   = nn.functional.mse_loss(new_vals, t_ret[idx])
                loss = pg + VF_COEF * vf - ENT_COEF * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # ── Logging / saving ─────────────────────────────────────────────────
        if update % LOG_EVERY == 0:
            recent = ep_real_scores[-200:] if ep_real_scores else [0.0]
            elapsed = time.time() - t0
            sps = (update * N_ENVS * N_STEPS) / elapsed
            print(
                f"update {update:5d}/{n_updates}  "
                f"steps {update*N_ENVS*N_STEPS:>9,}  "
                f"mean {np.mean(recent)*100:5.1f}%  "
                f"max {np.max(recent)*100:5.1f}%  "
                f"sps {sps:,.0f}"
            )

        if update % SAVE_EVERY == 0 or update == n_updates:
            torch.save({
                'model': model.state_dict(),
                'cfg':   CrashEnv.DEFAULT_CFG,
                'n_obs': env0.n_obs,
            }, MODEL_PATH)
            print(f"  ↳ saved {MODEL_PATH}")

    print(f"\nDone. Final model at {MODEL_PATH}")


if __name__ == '__main__':
    train()
