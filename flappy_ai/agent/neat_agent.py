"""Agente NEAT: rede neural cujos pesos E topologia evoluem juntos.

Usa a biblioteca neat-python. Diferente do GA (que fixa a topologia e evolui so
os pesos), o NEAT comeca com redes minimas (3 entradas -> 1 saida, sem nos
ocultos) e adiciona conexoes e nos conforme a evolucao exige -- emergindo a
arquitetura certa para o problema.

Saida da rede: 1 valor tanh. > 0 -> pular (action=1), <= 0 -> nao pular.
"""
from __future__ import annotations

import pickle

import neat
import numpy as np

from .base import Agent


class NeatAgent(Agent):
    """Individuo NEAT: encapsula um genoma e a rede feed-forward gerada dele."""

    def __init__(self, genome=None, config=None):
        self.genome = genome
        self.config = config
        self.net = None
        if genome is not None and config is not None:
            self.net = neat.nn.FeedForwardNetwork.create(genome, config)

    def act(self, state: np.ndarray, greedy: bool = True) -> int:
        output = self.net.activate(state.tolist())
        return 1 if output[0] > 0.0 else 0

    def state_dict(self) -> dict:
        # Genome e config sao objetos Python -- pickle os serializa para bytes
        # que o torch.save consegue empacotar junto com o resto do checkpoint.
        return {
            "genome": pickle.dumps(self.genome),
            "config": pickle.dumps(self.config),
        }

    def load_state_dict(self, state: dict) -> None:
        self.genome = pickle.loads(state["genome"])
        self.config = pickle.loads(state["config"])
        self.net = neat.nn.FeedForwardNetwork.create(self.genome, self.config)
