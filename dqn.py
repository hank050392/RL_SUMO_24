"""A small NumPy Double DQN for the three legal phase targets."""
import numpy as np

class DQN:
    def __init__(self, seed=47):
        self.rng = np.random.default_rng(seed)
        shapes = [(25, 64), (64, 48), (48, 3)]
        self.params = []
        for width, height in shapes:
            self.params.extend([self.rng.normal(0, np.sqrt(2 / width),
                                                size=(width, height)).astype(np.float32),
                                np.zeros(height, dtype=np.float32)])
        self.target = [p.copy() for p in self.params]
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]
        self.updates = 0

    @staticmethod
    def forward(inputs, params):
        w1, b1, w2, b2, w3, b3 = params
        hidden1 = np.maximum(inputs @ w1 + b1, 0)
        hidden2 = np.maximum(hidden1 @ w2 + b2, 0)
        return hidden2 @ w3 + b3, hidden1, hidden2

    def q(self, state):
        return self.forward(state[None, :], self.params)[0][0]

    def choose(self, state, allowed, epsilon=0.0):
        if len(allowed) == 1:
            return allowed[0]
        if epsilon and self.rng.random() < epsilon:
            return int(self.rng.choice(allowed))
        scores = self.q(state)
        return max(allowed, key=lambda action: scores[action])

    def update(self, batch):
        states, actions, rewards, next_states, done, masks = map(np.asarray, zip(*batch))
        online_next = self.forward(next_states, self.params)[0]
        next_actions = np.argmax(np.where(masks, online_next, -np.inf), axis=1)
        target_next = self.forward(next_states, self.target)[0]
        indices = np.arange(len(batch))
        expected = rewards + 0.98 * (1 - done) * target_next[indices, next_actions]
        outputs, hidden1, hidden2 = self.forward(states, self.params)
        errors = outputs[indices, actions] - expected
        output_gradient = np.zeros_like(outputs)
        output_gradient[indices, actions] = np.clip(errors, -1, 1) / len(batch)
        gradient2 = (output_gradient @ self.params[4].T) * (hidden2 > 0)
        gradient1 = (gradient2 @ self.params[2].T) * (hidden1 > 0)
        grads = [states.T @ gradient1, gradient1.sum(axis=0), hidden1.T @ gradient2,
                 gradient2.sum(axis=0), hidden2.T @ output_gradient, output_gradient.sum(axis=0)]
        self.updates += 1
        for param, first, second, grad in zip(self.params, self.first, self.second, grads):
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad * grad
            param -= (0.0005 * first / (1 - 0.9 ** self.updates)
                      / (np.sqrt(second / (1 - 0.999 ** self.updates)) + 1e-8))
        if self.updates % 180 == 0:
            self.target = [param.copy() for param in self.params]
        return float(np.mean(np.where(abs(errors) < 1, 0.5 * errors ** 2, abs(errors) - 0.5)))

    def save(self, path):
        np.savez_compressed(path, *self.params)

    def load(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            arrays = [checkpoint[f"arr_{index}"] for index in range(len(self.params))]
        if any(a.shape != p.shape for a, p in zip(arrays, self.params)):
            raise ValueError("Invalid checkpoint dimensions.")
        self.params = arrays
        self.target = [p.copy() for p in arrays]
        return self
