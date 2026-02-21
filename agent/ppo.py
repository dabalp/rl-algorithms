import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

import utils


class ActorCritic(nn.Module):
    def __init__(self, obs_shape, hidden_dim, action_dim):
        super().__init__()
        assert len(obs_shape) == 3

        self.features = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            repr_dim = self.features(dummy).reshape(1, -1).shape[1]

        self.policy_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        h = self.features(obs)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value


class PPOAgent:
    def __init__(
        self,
        name,
        obs_type,
        obs_shape,
        action_shape,
        hidden_dim,
        lr,
        gamma,
        gae_lambda,
        clip_eps,
        vf_coef,
        ent_coef,
        update_epochs,
        minibatch_size,
        max_grad_norm,
        device,
        use_wandb,
        **kwargs,
    ):
        self.name = name
        self.obs_type = obs_type
        self.obs_shape = obs_shape
        self.action_dim = action_shape[0]
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.use_wandb = use_wandb

        self.model = ActorCritic(obs_shape, hidden_dim, self.action_dim).to(self.device)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.train()

    def train(self, training=True):
        self.training = training
        self.model.train(training)

    def _dist_and_value(self, obs):
        logits, values = self.model(obs)
        dist = Categorical(logits=logits)
        return dist, values

    def act(self, obs, step, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        single_obs = obs_t.ndim == 3
        if single_obs:
            obs_t = obs_t.unsqueeze(0)

        dist, _ = self._dist_and_value(obs_t)
        actions = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        actions_np = actions.detach().cpu().numpy()
        if single_obs:
            return int(actions_np[0])
        return actions_np

    def act_with_info(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(0)
        dist, values = self._dist_and_value(obs_t)
        actions = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)
        return actions.detach().cpu().numpy(), log_probs, values

    def value(self, obs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(0)
        _, values = self._dist_and_value(obs_t)
        return values

    def update(self, rollout_buffer, step=None):
        metrics = {
            "ppo/policy_loss": 0.0,
            "ppo/value_loss": 0.0,
            "ppo/entropy": 0.0,
            "ppo/total_loss": 0.0,
        }
        num_updates = 0

        for _ in range(self.update_epochs):
            for batch in rollout_buffer.iter_minibatches(
                self.minibatch_size, self.device
            ):
                dist, values = self._dist_and_value(batch["obs"].float())
                new_log_probs = dist.log_prob(batch["actions"])
                entropy = dist.entropy().mean()

                log_ratio = new_log_probs - batch["old_log_probs"]
                ratio = log_ratio.exp()
                advantages = batch["advantages"]

                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
                ) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (batch["returns"] - values).pow(2).mean()
                total_loss = (
                    policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
                )

                self.optim.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optim.step()

                metrics["ppo/policy_loss"] += policy_loss.item()
                metrics["ppo/value_loss"] += value_loss.item()
                metrics["ppo/entropy"] += entropy.item()
                metrics["ppo/total_loss"] += total_loss.item()
                num_updates += 1

        if num_updates > 0:
            for key in metrics:
                metrics[key] /= num_updates

        return metrics
