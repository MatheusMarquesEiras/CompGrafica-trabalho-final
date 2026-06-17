"""Interface comum de agente.

Qualquer algoritmo (DQN, NEAT, um agente aleatorio para teste...) que implemente
esta interface pode ser usado pelo treino e pela demo sem mudar mais nada.
E isso que deixa o projeto aberto a "duas abordagens" de IA.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Agent(ABC):
    @abstractmethod
    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """Escolhe uma acao (0 ou 1) dado o estado.

        greedy=True desliga a exploracao -- use na demo, onde queremos o melhor
        comportamento aprendido, e nao exploracao aleatoria.
        """

    @abstractmethod
    def state_dict(self) -> dict:
        """Retorna o que precisa ser salvo no checkpoint."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Carrega os pesos a partir de um checkpoint."""
