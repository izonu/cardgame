"""Actor-Critic network for PPO."""
import torch
import torch.nn as nn
import numpy as np


class ActorCritic(nn.Module):
    def __init__(self, n_obs: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_obs, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor):
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def act(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = False):
        with torch.no_grad():
            logits, value = self(torch.FloatTensor(obs).unsqueeze(0))
            logits = logits.masked_fill(~torch.BoolTensor(mask).unsqueeze(0), float('-inf'))
            if deterministic:
                action = int(logits.argmax(dim=-1).item())
            else:
                action = int(torch.distributions.Categorical(logits=logits).sample().item())
        return action, float(value.item())
