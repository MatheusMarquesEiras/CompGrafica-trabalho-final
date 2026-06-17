"""Agente genetico: rede neural cujos pesos sao evoluidos por selecao natural.

Nao tem epsilon, replay buffer nem gradiente -- os pesos cruzam e mutam entre
geracoes. Usa a mesma QNetwork do DQN para que os checkpoints sejam compativeis
com a demo.

TODO (NEAT): implementar NeuroEvolution of Augmenting Topologies usando a lib
    neat-python (uv add neat-python). O NEAT evolui tambem a *topologia* da rede
    (nos e conexoes), nao so os pesos, o que permite redes mais complexas
    emergindo conforme necessario. Interface: mesma classe Agent, mesma demo,
    so o trainer e o config mudam. Referencia: neat-python.readthedocs.io
"""
from __future__ import annotations

import numpy as np
import torch

from .base import Agent
from .dqn import QNetwork


class GeneticAgent(Agent):
    """Um individuo da populacao: rede neural avaliada sem gradiente."""

    def __init__(self, state_size: int, n_actions: int, hidden: int = 128):
        self.net = QNetwork(state_size, n_actions, hidden)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def act(self, state: np.ndarray, greedy: bool = True) -> int:
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return int(self.net(s).argmax(dim=1).item())

    def get_weights(self) -> np.ndarray:
        return np.concatenate([p.numpy().ravel() for p in self.net.parameters()])

    def set_weights(self, w: np.ndarray) -> None:
        idx = 0
        for p in self.net.parameters():
            n = p.numel()
            p.copy_(torch.tensor(w[idx:idx + n].reshape(p.shape), dtype=torch.float32))
            idx += n

    def state_dict(self) -> dict:
        # Formato compativel com a demo (campo "algo" indica o tipo ao carregar).
        return {"net": self.net.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state["net"])


class GeneticPopulation:
    """Populacao de individuos com selecao elitista, crossover uniforme e mutacao."""

    def __init__(self, pop_size: int, state_size: int, n_actions: int,
                 hidden: int = 128, elite_frac: float = 0.2,
                 mutation_std: float = 0.1,
                 rng: np.random.Generator | None = None):
        self.pop_size = pop_size
        self.state_size = state_size
        self.n_actions = n_actions
        self.hidden = hidden
        self.elite_k = max(1, int(pop_size * elite_frac))
        self.mutation_std = mutation_std
        self.rng = rng or np.random.default_rng()
        self.individuals = [
            GeneticAgent(state_size, n_actions, hidden) for _ in range(pop_size)
        ]
        self._w_size = len(self.individuals[0].get_weights())

    def evaluate(self, game_cfg, seed: int) -> list[float]:
        """Roda cada individuo em uma partida completa e retorna os scores."""
        from ..game.simulation import FlappyGame
        fitnesses = []
        for agent in self.individuals:
            game = FlappyGame(game_cfg, np.random.default_rng(seed))
            state = game.reset()
            while game.alive:
                state, _, _ = game.step(agent.act(state))
            fitnesses.append(float(game.score))
        return fitnesses

    def evolve(self, fitnesses: list[float]) -> None:
        """Selecao elitista + crossover uniforme + mutacao gaussiana."""
        order = np.argsort(fitnesses)[::-1]
        elites = [self.individuals[i].get_weights() for i in order[:self.elite_k]]

        new_weights = list(elites)
        while len(new_weights) < self.pop_size:
            p1 = elites[self.rng.integers(len(elites))]
            p2 = elites[self.rng.integers(len(elites))]
            mask = self.rng.random(self._w_size) < 0.5
            child = np.where(mask, p1, p2)
            child += self.rng.normal(0, self.mutation_std, self._w_size)
            new_weights.append(child)

        for agent, w in zip(self.individuals, new_weights):
            agent.set_weights(w)

    def best(self, fitnesses: list[float]) -> GeneticAgent:
        return self.individuals[int(np.argmax(fitnesses))]

    def seed_from(self, weights: np.ndarray) -> None:
        """Inicializa a populacao ao redor de um conjunto de pesos (para retomar)."""
        self.individuals[0].set_weights(weights)
        for agent in self.individuals[1:]:
            noise = self.rng.normal(0, self.mutation_std * 3, self._w_size)
            agent.set_weights(weights + noise)
