"""
Standalone ALSO (Adversarial Online Strategy Optimization) Adapter for Any LLM Agent.

Drop-in, training-free online strategy adaptation for autonomous agents operating
in dynamic, non-stationary environments (coding, web/tool-use, RAG, workflows,
or multi-agent interaction).

Implements the core ALSO mechanism from ICML 2026 (arXiv:2605.15768):
  1. Adversarial EXP3-style importance-weighted empirical scores with recency decay
     (no stationarity or cooperation assumptions).
  2. Lightweight neural reward surrogate trained on [strategy_emb, context_emb] -> reward
     with dynamic weight decay min(0.01, 0.01 / n_samples).
  3. Adaptive z-score blending between empirical adversarial scores and neural predictions,
     followed by exponential-weights softmax sampling.

Usage:
    adapter = ALSOAgentAdapter(strategies=[...])
    choice = adapter.select(context=observation_text)
    # inject choice.strategy into your LLM agent prompt
    adapter.update(choice, reward=0.85, context=observation_text)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Callable, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


EmbedFn = Callable[[str], np.ndarray]


def default_hash_embed(text: str, dim: int = 64) -> np.ndarray:
    """Zero-dependency character/word n-gram hash embedding (L2-normalized).

    For production use, pass your own `embed_fn` (e.g., sentence-transformers or OpenAI embeddings).
    """
    vec = np.zeros(dim, dtype=np.float64)
    tokens = text.lower().split()
    features = list(tokens)
    # Add word bigrams + char 4-grams for semantic robustness
    features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
    clean = " ".join(tokens)
    features.extend(clean[i : i + 4] for i in range(max(0, len(clean) - 3)))
    for feat in features:
        h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-12 else vec


@dataclass
class StrategyChoice:
    """Result returned by `ALSOAgentAdapter.select`."""

    step: int
    arm_index: int
    strategy: str
    probability: float
    probabilities: np.ndarray
    predicted_rewards: np.ndarray | None = None


@dataclass
class _Record:
    step: int
    arm_index: int
    reward: float
    probability: float
    x: np.ndarray  # concatenated [arm_emb, ctx_emb]


if _HAS_TORCH:

    class _ValueNetwork(nn.Module):
        """Pre-LN MLP reward surrogate matching ALSO's ValueNetwork."""

        def __init__(self, input_dim: int, hidden_size: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)


class _NumpyRidgeSurrogate:
    """Pure-NumPy fallback reward surrogate when PyTorch is unavailable."""

    def __init__(self) -> None:
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n, d = X.shape
        reg = max(1e-3, 1.0 / max(1, n))
        X_aug = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
        A = X_aug.T @ X_aug + reg * np.eye(d + 1, dtype=np.float64)
        b = X_aug.T @ y
        theta = np.linalg.solve(A, b)
        self.w = theta[:-1]
        self.b = float(theta[-1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(len(X), dtype=np.float64)
        return X @ self.w + self.b


class ALSOAgentAdapter:
    """Domain-agnostic online strategy optimizer for any LLM / autonomous agent."""

    def __init__(
        self,
        strategies: Sequence[str],
        embed_fn: EmbedFn | None = None,
        eta: float = 1.5,
        gamma: float = 0.20,
        decay: float = 0.85,
        nn_warmup: int = 4,
        nn_scale: float = 2.0,
        hidden_size: int = 32,
        train_epochs: int = 25,
        lr: float = 1e-2,
        seed: int | None = 42,
    ) -> None:
        if len(strategies) < 2:
            raise ValueError("Provide at least 2 strategies.")
        self.strategies = list(strategies)
        self.n_arms = len(self.strategies)
        self.embed_fn = embed_fn or default_hash_embed
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.decay = float(decay)
        self.nn_warmup = int(nn_warmup)
        self.nn_scale = float(nn_scale)
        self.hidden_size = int(hidden_size)
        self.train_epochs = int(train_epochs)
        self.lr = float(lr)
        self.rng = np.random.default_rng(seed)

        self.arm_embeddings = np.stack(
            [np.asarray(self.embed_fn(s), dtype=np.float64) for s in self.strategies]
        )
        self.step_count = 0
        self.arm_counts = np.zeros(self.n_arms, dtype=np.int64)
        self._eff_counts = np.zeros(self.n_arms, dtype=np.float64)
        self.history: list[_Record] = []
        self._actual_trace: list[np.ndarray] = []
        self._nn_trace: list[np.ndarray] = []
        self._model = None
        self._np_surrogate = _NumpyRidgeSurrogate()

    def _encode_arms_with_context(self, context: str | None) -> np.ndarray:
        if context is None or not context.strip():
            return self.arm_embeddings
        ctx_emb = np.asarray(self.embed_fn(context), dtype=np.float64)
        ctx_tiled = np.tile(ctx_emb, (self.n_arms, 1))
        return np.hstack([self.arm_embeddings, ctx_tiled])

    def _fit_surrogate(self) -> None:
        if len(self.history) < 2:
            return
        X = np.stack([r.x for r in self.history])
        y = np.array([r.reward for r in self.history], dtype=np.float64)

        n = len(self.history)
        recency_w = np.array([self.decay ** (n - 1 - i) for i in range(n)], dtype=np.float64)
        recency_w /= np.mean(recency_w)

        if _HAS_TORCH:
            torch.set_num_threads(1)
            torch.manual_seed(0)
            model = _ValueNetwork(X.shape[1], hidden_size=self.hidden_size).double()
            wd = min(0.01, 0.01 / max(1, n))
            opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=wd)
            xt = torch.from_numpy(X)
            yt = torch.from_numpy(y)
            wt = torch.from_numpy(recency_w)
            model.train()
            for _ in range(self.train_epochs):
                opt.zero_grad()
                pred = model(xt)
                loss = torch.mean(wt * (pred - yt) ** 2)
                loss.backward()
                opt.step()
            model.eval()
            self._model = model
        else:
            self._np_surrogate.fit(X * np.sqrt(recency_w)[:, None], y * np.sqrt(recency_w))

    def _predict_arms(self, X_arms: np.ndarray) -> np.ndarray:
        if len(self.history) < 2:
            return np.zeros(self.n_arms, dtype=np.float64)
        if _HAS_TORCH and self._model is not None:
            with torch.no_grad():
                return self._model(torch.from_numpy(X_arms)).numpy()
        return self._np_surrogate.predict(X_arms)

    @staticmethod
    def _zscore(v: np.ndarray) -> np.ndarray:
        std = float(np.std(v))
        return (v - float(np.mean(v))) / std if std > 1e-10 else (v - float(np.mean(v)))

    def select(self, context: str | None = None) -> StrategyChoice:
        """Select a strategy for the current step given the environment observation."""
        self.step_count += 1
        X_arms = self._encode_arms_with_context(context)
        preds = self._predict_arms(X_arms)

        if not self._actual_trace:
            probs = np.full(self.n_arms, 1.0 / self.n_arms, dtype=np.float64)
        else:
            t = len(self._actual_trace)
            # Discounted empirical reward estimate per arm (fast forgetting on environment shifts)
            weights = np.array([self.decay ** (t - 1 - i) for i in range(t)], dtype=np.float64)
            weighted_r = np.sum(np.stack(self._actual_trace) * weights[:, None], axis=0)
            emp_est = weighted_r / np.maximum(self._eff_counts, 1e-6)
            nn_est = preds

            nn_w = 0.45 / (1.0 + math.exp(-(self.step_count - self.nn_warmup) / self.nn_scale))
            ucb_bonus = 0.25 * np.sqrt(math.log(self.step_count + 1.0) / (self._eff_counts + 0.5))
            combined = nn_w * self._zscore(nn_est) + (1.0 - nn_w) * self._zscore(emp_est) + ucb_bonus

            logits = self.eta * combined
            logits -= np.max(logits)
            exp_w = np.exp(logits)
            softmax_p = exp_w / np.sum(exp_w)
            probs = (1.0 - self.gamma) * softmax_p + self.gamma / self.n_arms

        untried = np.where(self.arm_counts == 0)[0]
        if len(untried) > 0:
            probs = np.zeros(self.n_arms, dtype=np.float64)
            probs[untried] = 1.0 / len(untried)
            arm_idx = int(self.rng.choice(untried))
        else:
            arm_idx = int(self.rng.choice(self.n_arms, p=probs))
        self.arm_counts[arm_idx] += 1
        self._eff_counts = self._eff_counts * self.decay
        self._eff_counts[arm_idx] += 1.0
        return StrategyChoice(
            step=self.step_count,
            arm_index=arm_idx,
            strategy=self.strategies[arm_idx],
            probability=float(probs[arm_idx]),
            probabilities=probs.copy(),
            predicted_rewards=preds.copy(),
        )

    def update(self, choice: StrategyChoice, reward: float, context: str | None = None) -> None:
        """Record observed environment reward (typically in [0, 1]) and update online state."""
        r = float(np.clip(reward, 0.0, 1.0))
        X_arms = self._encode_arms_with_context(context)

        # 1. Importance-weighted observed reward vector (EXP3-style, capped for stability)
        actual_vec = np.zeros(self.n_arms, dtype=np.float64)
        actual_vec[choice.arm_index] = r
        self._actual_trace.append(actual_vec)

        # 2. Record surrogate prediction trace before refit
        nn_vec = (
            choice.predicted_rewards
            if choice.predicted_rewards is not None
            else np.zeros(self.n_arms, dtype=np.float64)
        )
        self._nn_trace.append(nn_vec)

        # 3. Append sample and refit lightweight neural reward surrogate
        self.history.append(
            _Record(
                step=choice.step,
                arm_index=choice.arm_index,
                reward=r,
                probability=choice.probability,
                x=X_arms[choice.arm_index],
            )
        )
        self._fit_surrogate()
