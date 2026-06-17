"""DQN: rede neural + agente. E aqui que a GPU entra.

A rede e pequena (o Flappy nao precisa de mais), entao o ganho da 4070 vem
sobretudo de rodar muitos ambientes/batches grandes, nao do tamanho do modelo.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TrainConfig
from .base import Agent


class QNetwork(nn.Module):
    """MLP simples: estado -> valor Q de cada acao."""

    def __init__(self, state_size: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent(Agent):
    def __init__(self, state_size: int, n_actions: int, cfg: TrainConfig,
                 device: str | None = None):
        self.cfg = cfg
        self.n_actions = n_actions
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNetwork(state_size, n_actions).to(self.device)
        self.target_net = QNetwork(state_size, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.lr)

        self.epsilon = cfg.epsilon_start
        self.learn_steps = 0

    # --- escolha de acao -------------------------------------------------
    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    # --- passo de aprendizado (Bellman / Q-learning com rede) ------------
    def learn(self, batch) -> float:
        states, actions, rewards, next_states, dones = batch
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        # Q(s, a) previsto pela rede atual.
        q = self.policy_net(states).gather(1, actions)
        # Alvo: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            q_next = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.cfg.gamma * q_next * (1.0 - dones)

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.cfg.target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())

    def decay_epsilon(self) -> None:
        c = self.cfg
        frac = min(1.0, self.learn_steps / c.epsilon_decay)
        self.epsilon = c.epsilon_start + frac * (c.epsilon_end - c.epsilon_start)

    # --- checkpoint ------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "policy": self.policy_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "learn_steps": self.learn_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        self.policy_net.load_state_dict(state["policy"])
        self.target_net.load_state_dict(state["policy"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self.epsilon = state.get("epsilon", self.cfg.epsilon_end)
        self.learn_steps = state.get("learn_steps", 0)
