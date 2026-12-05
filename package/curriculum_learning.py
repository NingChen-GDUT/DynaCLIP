"""Curriculum Learning Module, DynaCLIP section III-C."""

import numpy as np
import torch

from .models.appo import APPO, PrioritizedReplayBuffer


class CurriculumLearningModule:
    """Curriculum Learning Module (DynaCLIP section III-C)."""

    def __init__(self, model, full_dataset, device, max_input_dim=512, entropy_coef=0.01):
        self.model = model
        self.device = device
        self.full_dataset = full_dataset
        self.max_input_dim = max_input_dim
        self.policy_net = APPO(self.model, max_input_dim=max_input_dim, entropy_coef=entropy_coef).to(device)
        self.learning_rate = 0.0
        self.epoch_progress = 0.0
        self.current_step = 0
        self.full_indices = list(range(len(full_dataset)))
        self.current_indices = []
        self.remaining_indices = self.full_indices.copy()
        self.replay_buffer = PrioritizedReplayBuffer(max_trajectory_length=1000, device=device)
        self.trajectory = []
        self.value_estimate = torch.zeros(1, device=self.device)
        self.last_loss = 0.0
        self.epsilon = 0.5
        self.epsilon_decay = 0.99
        self.min_epsilon = 0.1
        self.strategy_ratios = [0.1, 0.3, 0.5]
        self.action_counts = [0] * len(self.strategy_ratios)
        self.accuracy_history = []

    def get_policy_state(self, model):
        state = {
            'grad_stats': self.get_grad_features(model).float(),
            'current_loss': torch.tensor(self.last_loss, dtype=torch.float32, device=self.device),
            'learning_rate': torch.tensor(self.learning_rate, dtype=torch.float32, device=self.device),
            'epoch_progress': torch.tensor(self.epoch_progress, dtype=torch.float32, device=self.device),
        }
        return torch.cat([v.view(-1) for v in state.values()])

    def get_grad_features(self, model):
        grad_stats = []
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad = param.grad.detach().clone()
                stats = [
                    grad.mean().unsqueeze(0).float(),
                    grad.std().unsqueeze(0).float(),
                    grad.norm().unsqueeze(0).float()
                ]
                grad_stats.extend(stats)

        global_grads = torch.cat([g.grad.flatten() for g in model.parameters() if g.grad is not None])
        global_norm = global_grads.norm().unsqueeze(0).float()
        grad_stats.append(global_norm)

        step_tensor = torch.tensor(
            [self.current_step / 100.0],
            device=self.device,
            dtype=torch.float32
        )
        grad_stats.append(step_tensor)

        return torch.cat(grad_stats)

    def select_samples(self, model):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        if hasattr(model, 'moe_scores'):
            expert_usage = model.moe_scores.mean(dim=0).cpu().numpy()
        else:
            expert_usage = np.ones(len(self.strategy_ratios)) / len(self.strategy_ratios)

        if np.random.rand() < self.epsilon:
            untried_actions = [i for i, cnt in enumerate(self.action_counts) if cnt == 0]
            if untried_actions:
                action = np.random.choice(untried_actions)
            else:
                action_probs = expert_usage / expert_usage.sum()
                action = np.random.choice(len(self.strategy_ratios), p=action_probs)
        else:
            with torch.no_grad():
                state = self.get_policy_state(model).float()
                state = torch.cat([
                    state,
                    torch.tensor(expert_usage, dtype=torch.float32).to(state.device)
                ])
                action_probs = self.policy_net(state.unsqueeze(0))[1].squeeze()
                action = torch.argmax(action_probs).item()

        self.action_counts[action] += 1

        add_ratio = self.strategy_ratios[action] * (
            1 + 0.1 * np.log(self.action_counts[action] + 1) + 0.2 * expert_usage[action]
        )
        current_size = int(len(self.full_dataset) * add_ratio)

        return current_size

    def update_policy(self, val_metrics):
        current_r1 = val_metrics.get('R1', 0.0)
        current_accuracy = val_metrics.get('accuracy', 0.0)

        if not hasattr(self, 'best_metrics'):
            self.best_metrics = {
                'R1': current_r1,
                'accuracy': current_accuracy
            }
            self.history = {
                'R1': [current_r1],
                'accuracy': [current_accuracy]
            }
        else:
            if current_r1 > self.best_metrics['R1']:
                self.best_metrics['R1'] = current_r1
            if current_accuracy > self.best_metrics['accuracy']:
                self.best_metrics['accuracy'] = current_accuracy
            self.history['R1'].append(current_r1)
            self.history['accuracy'].append(current_accuracy)

        base_reward = np.sqrt(current_r1 * current_accuracy)
        penalties = 0.0

        r1_drop = self.best_metrics['R1'] - current_r1
        acc_drop = self.best_metrics['accuracy'] - current_accuracy
        penalties -= 0.3 * (max(0, r1_drop) + max(0, acc_drop))

        if len(self.history['R1']) >= 2:
            prev_r1 = self.history['R1'][-2]
            prev_acc = self.history['accuracy'][-2]
            penalties -= 0.1 * (abs(current_r1 - prev_r1) + abs(current_accuracy - prev_acc))

        action_probs = np.array(self.action_counts) / sum(self.action_counts)
        entropy = -np.sum(action_probs * np.log(action_probs + 1e-8))
        penalties -= 0.2 * entropy

        total_reward = base_reward + penalties

        trajectory = self.replay_buffer.sample_last_trajectory()
        if not trajectory:
            return

        states = torch.stack([t['state'] for t in trajectory]).to(self.device)
        actions = torch.LongTensor([t['action'] for t in trajectory]).to(self.device)
        old_log_probs = torch.stack([t['old_log_probs'] for t in trajectory]).to(self.device)
        returns = torch.Tensor(
            self._compute_discounted_returns(
                [total_reward] * len(trajectory),
                gamma=self.gamma
            )
        ).to(self.device)

        values = torch.cat([t['value'] for t in trajectory]).squeeze()
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            loss_dict = self.policy_net.compute_appo_loss(
                states=states,
                actions=actions,
                advantages=advantages,
                old_log_probs=old_log_probs,
                clip_epsilon=self.clip_epsilon,
                kl_beta=self.kl_beta
            )
            self.optimizer.zero_grad()
            loss_dict['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            self.optimizer.step()

            with torch.no_grad():
                new_values = self.policy_net.value_net(states).squeeze()
                td_errors = returns - new_values
                priorities = (td_errors.abs() + 1e-6).cpu().numpy()
                self.replay_buffer.update_priorities(priorities)

    def _compute_discounted_returns(self, rewards, gamma=0.99):
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        return returns
