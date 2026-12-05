"""Adaptive Priority-based Policy Optimization (APPO), DynaCLIP section III-D."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class APPO(nn.Module):
    """Value and policy networks for Adaptive Priority-based Policy Optimization."""

    def __init__(self, model, max_input_dim=512, entropy_coef=0.01):
        super().__init__()
        self.max_input_dim = max_input_dim
        self.entropy_coef = entropy_coef
        self.value_net = nn.Sequential(
            nn.Linear(max_input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1)
        )
        self.policy_net = nn.Sequential(
            nn.Linear(max_input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 3),
            nn.Softmax(dim=-1)
        )
        self.shared_base = nn.Sequential(
            nn.Linear(max_input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU()
        )

    def forward(self, x):
        input_dim = x.size(-1)
        if input_dim > self.max_input_dim:
            x = x[..., :self.max_input_dim]
        elif input_dim < self.max_input_dim:
            pad_size = self.max_input_dim - input_dim
            x = F.pad(x, (0, pad_size))

        shared_feature = self.shared_base(x)

        value = self.value_net(shared_feature)

        policy = self.policy_net(shared_feature)

        return value, policy

    def compute_appo_loss(
        self,
        states,
        actions,
        advantages,
        old_log_probs,
        clip_epsilon=0.2,
        kl_beta=0.2
    ):
        _, current_probs = self(states)
        current_log_probs = torch.log(
            current_probs.gather(1, actions.unsqueeze(1)).squeeze(1) + 1e-8
        )

        ratio = torch.exp(current_log_probs - old_log_probs.detach())
        clipped_ratio = torch.clamp(ratio, 1-clip_epsilon, 1+clip_epsilon)
        ppo_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        kl_penalty = (old_log_probs.exp() * (old_log_probs - current_log_probs)).mean()

        entropy = -(current_probs * torch.log(current_probs + 1e-8)).sum(dim=-1).mean()

        total_loss = (
            ppo_loss +
            kl_beta * kl_penalty -
            self.entropy_coef * entropy
        )

        return {
            "total": total_loss,
            "ppo": ppo_loss,
            "kl": kl_penalty,
            "entropy": entropy
        }

    compute_loss = compute_appo_loss


class PrioritizedReplayBuffer:
    def __init__(self, max_trajectory_length=1000, alpha=0.6, device="cpu"):
        """Create a replay buffer with bounded capacity and priority exponent alpha."""
        self.buffer = []
        self.priorities = np.zeros((max_trajectory_length,), dtype=np.float32)
        self.max_trajectory_length = max_trajectory_length
        self.device = device
        self.alpha = alpha
        self.pos = 0

    def sample_last_trajectory(self):
        if self.buffer:
            return self.buffer[-1]
        else:
            return None
    def push_trajectory(self, trajectory, priority):
        """Store a trajectory with its initial priority."""
        if len(self.buffer) < self.max_trajectory_length:
            self.buffer.append(trajectory)
        else:
            self.buffer[self.pos] = trajectory
        self.priorities[self.pos] = priority ** self.alpha
        self.pos = (self.pos + 1) % self.max_trajectory_length

    def sample_sequential(self, batch_size, beta=0.4):
        """Return sampled trajectories, their indices, and importance weights."""
        if len(self.buffer) == 0:
            return [], [], torch.ones(batch_size)

        probs = self.priorities[:len(self.buffer)]
        probs = probs / probs.sum()

        indices = np.random.choice(
            len(self.buffer),
            size=batch_size,
            p=probs,
            replace=True
        )
        samples = [self.buffer[i] for i in indices]

        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights).to(self.device)

        return samples, indices, weights

    def update_priorities(self, indices, priorities):
        """Update the sampled priorities from their new TD errors."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority ** self.alpha

    def compute_gae(self, rewards, values, gamma=0.99, lam=0.95):
        """Compute generalized advantage estimates."""
        advantages = []
        last_gae = 0
        next_value = values[-1]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * next_value - values[t]
            last_gae = delta + gamma * lam * last_gae
            advantages.append(last_gae)
            next_value = values[t]
        return advantages[::-1]

    def __len__(self):
        return len(self.buffer)
