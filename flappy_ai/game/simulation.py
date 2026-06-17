"""Simulacao do Flappy Bird -- pura, sem nenhuma dependencia de OpenGL.

Esta e a peca compartilhada: o treino a roda o mais rapido possivel (headless)
e o modo demo a roda a 60 FPS enquanto o renderizador a desenha. De proposito,
nada de grafico e importado aqui -- e isso que permite treinar rapido.
"""
from __future__ import annotations

import numpy as np

from ..config import GameConfig


class FlappyGame:
    def __init__(self, cfg: GameConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng           # gerador semeado -> sequencia de canos reproduzivel
        self.reset()

    def reset(self) -> np.ndarray:
        c = self.cfg
        self.bird_y = c.height / 2
        self.bird_vy = 0.0
        self.score = 0
        self.alive = True
        # Cada cano e [x, centro_do_vao_y]. Comecamos com alguns a frente.
        first_x = c.width + 80
        self.pipes: list[list[float]] = [
            [first_x + i * c.pipe_spacing, self._random_gap()] for i in range(3)
        ]
        return self.get_state()

    def _random_gap(self) -> float:
        c = self.cfg
        margin = c.pipe_gap / 2 + 40
        return float(self.rng.uniform(margin, c.height - margin))

    def _next_pipe(self) -> list[float]:
        """O primeiro cano ainda a frente (ou na altura) do passaro."""
        c = self.cfg
        for p in self.pipes:
            if p[0] + c.pipe_width >= c.bird_x:
                return p
        return self.pipes[-1]

    def get_state(self) -> np.ndarray:
        """Vetor normalizado que a IA enxerga: [dy, dx, velocidade]."""
        c = self.cfg
        p = self._next_pipe()
        dy = (p[1] - self.bird_y) / c.height   # distancia vertical ate o centro do vao
        dx = (p[0] - c.bird_x) / c.width       # distancia horizontal ate o cano
        vy = self.bird_vy / 10.0               # velocidade normalizada
        return np.array([dy, dx, vy], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """Avanca um frame. Retorna (estado, recompensa, fim)."""
        c = self.cfg
        if action == 1:
            self.bird_vy = c.flap_impulse
        self.bird_vy += c.gravity
        self.bird_y += self.bird_vy

        reward = 0.1  # recompensa por sobreviver mais um frame

        # Penaliza ficar perto do teto (y=0) ou do chao (y=height).
        margin = c.height * 0.15
        if self.bird_y < margin or self.bird_y > c.height - margin:
            reward -= 0.05
        for p in self.pipes:
            passed_before = p[0] + c.pipe_width < c.bird_x
            p[0] -= c.pipe_speed
            passed_after = p[0] + c.pipe_width < c.bird_x
            if passed_after and not passed_before:
                self.score += 1
                reward += 1.0  # passou por um cano

        # Recicla o cano que saiu da tela, criando um novo no fim.
        if self.pipes and self.pipes[0][0] + c.pipe_width < 0:
            self.pipes.pop(0)
            last_x = self.pipes[-1][0]
            self.pipes.append([last_x + c.pipe_spacing, self._random_gap()])

        if self._collision():
            self.alive = False
            reward = -1.0  # morreu

        return self.get_state(), reward, (not self.alive)

    def _collision(self) -> bool:
        c = self.cfg
        # Chao e teto.
        if self.bird_y - c.bird_size / 2 <= 0 or self.bird_y + c.bird_size / 2 >= c.height:
            return True
        # Canos (colisao por caixa -- AABB).
        bx0, bx1 = c.bird_x - c.bird_size / 2, c.bird_x + c.bird_size / 2
        by0, by1 = self.bird_y - c.bird_size / 2, self.bird_y + c.bird_size / 2
        for px, gap in self.pipes:
            if bx1 < px or bx0 > px + c.pipe_width:
                continue  # sem sobreposicao horizontal com este cano
            top, bottom = gap - c.pipe_gap / 2, gap + c.pipe_gap / 2
            if by0 < top or by1 > bottom:
                return True
        return False
