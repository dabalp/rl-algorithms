from __future__ import annotations

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, rollout_steps: int, num_envs: int, obs_shape: tuple[int, ...]):
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.obs_shape = obs_shape
        self.reset()

    def reset(self):
        t, n = self.rollout_steps, self.num_envs
        self.obs = torch.zeros((t, n, *self.obs_shape), dtype=torch.uint8)
        self.actions = torch.zeros((t, n), dtype=torch.long)
        self.rewards = torch.zeros((t, n), dtype=torch.float32)
        self.dones = torch.zeros((t, n), dtype=torch.bool)
        self.log_probs = torch.zeros((t, n), dtype=torch.float32)
        self.values = torch.zeros((t, n), dtype=torch.float32)
        self.advantages = torch.zeros((t, n), dtype=torch.float32)
        self.returns = torch.zeros((t, n), dtype=torch.float32)
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        log_probs: torch.Tensor,
        values: torch.Tensor,
    ):
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer is full. Call reset() after update.")

        self.obs[self.ptr] = torch.as_tensor(obs, dtype=torch.uint8)
        self.actions[self.ptr] = torch.as_tensor(actions, dtype=torch.long)
        self.rewards[self.ptr] = torch.as_tensor(rewards, dtype=torch.float32)
        self.dones[self.ptr] = torch.as_tensor(dones, dtype=torch.bool)
        self.log_probs[self.ptr] = log_probs.detach().cpu()
        self.values[self.ptr] = values.detach().cpu()
        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ):
        if self.ptr != self.rollout_steps:
            raise RuntimeError("RolloutBuffer must be full before computing returns.")

        advantages = torch.zeros(self.num_envs, dtype=torch.float32)
        last_values = last_values.detach().cpu().to(torch.float32)

        for t in reversed(range(self.rollout_steps)):
            next_values = last_values if t == self.rollout_steps - 1 else self.values[t + 1]
            non_terminal = 1.0 - self.dones[t].to(torch.float32)
            delta = self.rewards[t] + gamma * next_values * non_terminal - self.values[t]
            advantages = delta + gamma * gae_lambda * non_terminal * advantages
            self.advantages[t] = advantages

        self.returns = self.advantages + self.values

    def iter_minibatches(self, minibatch_size: int, device: torch.device):
        t, n = self.rollout_steps, self.num_envs
        total = t * n

        obs = self.obs.view(total, *self.obs_shape).to(device)
        actions = self.actions.view(total).to(device)
        old_log_probs = self.log_probs.view(total).to(device)
        returns = self.returns.view(total).to(device)
        advantages = self.advantages.view(total).to(device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        indices = torch.randperm(total, device=device)
        for start in range(0, total, minibatch_size):
            end = start + minibatch_size
            mb_idx = indices[start:end]
            yield {
                "obs": obs[mb_idx],
                "actions": actions[mb_idx],
                "old_log_probs": old_log_probs[mb_idx],
                "returns": returns[mb_idx],
                "advantages": advantages[mb_idx],
            }
