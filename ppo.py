"""Masked PPO-Clip for the three signal phase targets."""
import numpy as np

from dqn import DQN


def probabilities(logits, allowed):
    masked = np.where(allowed, logits, -np.inf)
    weights = np.exp(masked - masked.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class Network:
    def __init__(self, rng, outputs, output_scale):
        self.params = [
            rng.normal(0, np.sqrt(2 / 25), (25, 64)).astype(np.float32),
            np.zeros(64, np.float32),
            rng.normal(0, np.sqrt(2 / 64), (64, 48)).astype(np.float32),
            np.zeros(48, np.float32),
            rng.normal(0, output_scale, (48, outputs)).astype(np.float32),
            np.zeros(outputs, np.float32),
        ]
        self.first = [np.zeros_like(param) for param in self.params]
        self.second = [np.zeros_like(param) for param in self.params]
        self.updates = 0

    def forward(self, states):
        return DQN.forward(states, self.params)

    def update(self, states, hidden1, hidden2, output_gradient, rate):
        grad2 = (output_gradient @ self.params[4].T) * (hidden2 > 0)
        grad1 = (grad2 @ self.params[2].T) * (hidden1 > 0)
        gradients = (states.T @ grad1, grad1.sum(axis=0), hidden1.T @ grad2,
                     grad2.sum(axis=0), hidden2.T @ output_gradient, output_gradient.sum(axis=0))
        scale = min(1.0, 0.5 / (np.sqrt(sum(np.sum(g * g) for g in gradients)) + 1e-8))
        self.updates += 1
        for param, first, second, gradient in zip(self.params, self.first, self.second, gradients):
            gradient = gradient * scale
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient ** 2
            param -= rate * (first / (1 - 0.9 ** self.updates)) / (
                np.sqrt(second / (1 - 0.999 ** self.updates)) + 1e-8
            )


class PPO:
    def __init__(self, seed=47):
        self.rng = np.random.default_rng(seed)
        self.actor = Network(self.rng, 3, output_scale=0.01)
        self.critic = Network(self.rng, 1, output_scale=0.1)

    def policy(self, state, allowed):
        mask = np.isin(np.arange(3), allowed)
        return probabilities(self.actor.forward(state[None, :])[0][0], mask)

    def choose(self, state, allowed):
        return int(self.policy(state, allowed).argmax())

    def value(self, state):
        return float(self.critic.forward(state[None, :])[0][0, 0])

    def sample(self, state, allowed):
        policy = self.policy(state, allowed)
        action = int(self.rng.choice(3, p=policy.astype(np.float64) / float(policy.sum(dtype=np.float64))))
        return action, float(np.log(policy[action])), self.value(state)

    def update(self, rollout):
        states, masks, actions, old_logp, advantages, returns = map(np.asarray, zip(*rollout))
        actions = actions.astype(int)
        advantages = advantages.astype(np.float32)
        returns = returns.astype(np.float32)
        decision_indices = np.flatnonzero(masks.sum(axis=1) > 1)
        if decision_indices.size:
            choices = advantages[decision_indices]
            advantages[decision_indices] = (choices - choices.mean()) / (choices.std() + 1e-8)

        for _ in range(4):
            order = self.rng.permutation(decision_indices)
            for start in range(0, len(order), 64):
                ids = order[start:start + 64]
                logits, hidden1, hidden2 = self.actor.forward(states[ids])
                policy = probabilities(logits, masks[ids])
                chosen = (np.arange(len(ids)), actions[ids])
                ratio = np.exp(np.log(np.maximum(policy[chosen], 1e-12)) - old_logp[ids])
                gains = advantages[ids]
                active = np.where(gains >= 0, ratio <= 1.2, ratio >= 0.8)
                policy[chosen] -= 1
                gradient = policy * (active * ratio * gains / len(ids))[:, None]
                self.actor.update(states[ids], hidden1, hidden2, gradient, rate=0.0003)

            order = self.rng.permutation(len(rollout))
            for start in range(0, len(order), 64):
                ids = order[start:start + 64]
                value, hidden1, hidden2 = self.critic.forward(states[ids])
                gradient = (value - returns[ids, None]) / len(ids)
                self.critic.update(states[ids], hidden1, hidden2, gradient, rate=0.001)

    def save(self, path):
        np.savez_compressed(path, *self.actor.params, *self.critic.params)

    def load(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            arrays = [checkpoint[f"arr_{index}"] for index in range(12)]
        for network, params in ((self.actor, arrays[:6]), (self.critic, arrays[6:])):
            if any(actual.shape != expected.shape or not np.isfinite(actual).all()
                   for actual, expected in zip(params, network.params)):
                raise ValueError("Invalid PPO checkpoint.")
            network.params = params
        return self


def discounted_advantages(rewards, values, bootstrap=0.0):
    """Compute GAE for one trajectory, including a bootstrap value if cut short."""
    advantages = np.empty(len(rewards), dtype=np.float32)
    gae, next_value = 0.0, bootstrap
    for index in range(len(rewards) - 1, -1, -1):
        delta = rewards[index] + 0.98 * next_value - values[index]
        gae = delta + 0.98 * 0.95 * gae
        advantages[index] = gae
        next_value = values[index]
    return advantages
