"""Renderizador: desenha o estado do jogo como quads coloridos ou texturizados.

Sistema de coordenadas: y=0 no topo, y=height na base -- igual a simulacao.
Se houver PNGs em assets/ (bird.png, pipe.png, background.png), usa sprites;
caso contrario, retangulos coloridos deixam a demo funcionar imediatamente.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from OpenGL.GL import *  # noqa: F401,F403

from ..config import GameConfig
from ..game.simulation import FlappyGame
from . import glutils

# Shaders para retangulos de cor solida (sem textura).
_COLOR_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(in_pos, 0.0, 1.0); }
"""

_COLOR_FRAG = """
#version 330 core
uniform vec4 u_color;
out vec4 frag;
void main() { frag = u_color; }
"""


def ortho(left: float, right: float, bottom: float, top: float) -> np.ndarray:
    """Matriz de projecao ortografica 2D (coordenadas do mundo -> clip)."""
    m = np.identity(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -1.0
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    return m


class Renderer:
    def __init__(self, cfg: GameConfig, assets_dir=None):
        self.cfg = cfg
        self.assets_dir = Path(assets_dir) if assets_dir is not None else None

        self.program = glutils.create_program()
        self.color_program = glutils.create_program(_COLOR_VERT, _COLOR_FRAG)

        # Inverte o eixo y para que y=0 fique no topo (igual a simulacao, onde
        # a gravidade aumenta bird_y em direcao ao chao em y=height).
        self.proj = ortho(0, cfg.width, cfg.height, 0)

        self._setup_quad()
        self._load_textures()

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _load_textures(self) -> None:
        self.tex_bird: int | None = None
        self.tex_pipe: int | None = None
        self.tex_bg: int | None = None
        if self.assets_dir is None:
            return
        for attr, name in [("tex_bird", "bird.png"),
                            ("tex_pipe", "pipe.png"),
                            ("tex_bg",   "background.png")]:
            p = self.assets_dir / name
            if p.exists():
                setattr(self, attr, glutils.load_texture(p))

    def _setup_quad(self) -> None:
        # Quad unitario (0..1) x (0..1) com coordenadas de textura.
        vertices = np.array([
            # pos      uv
            0, 0,      0, 0,
            1, 0,      1, 0,
            1, 1,      1, 1,
            0, 1,      0, 1,
        ], dtype=np.float32)
        indices = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)

        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        stride = 4 * 4  # 4 floats por vertice
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)

    def _mvp(self, x: float, y: float, w: float, h: float) -> np.ndarray:
        """MVP para um retangulo com canto superior-esquerdo em (x, y) e dimensoes w x h."""
        model = np.identity(4, dtype=np.float32)
        model[0, 0] = w
        model[1, 1] = h
        model[0, 3] = x
        model[1, 3] = y
        return self.proj @ model

    def draw_sprite(self, tex: int, x: float, y: float, w: float, h: float) -> None:
        """Desenha uma textura num retangulo (canto superior-esquerdo x, y)."""
        mvp = self._mvp(x, y, w, h)
        glUseProgram(self.program)
        # GL_TRUE: NumPy e row-major; OpenGL espera column-major.
        glUniformMatrix4fv(glGetUniformLocation(self.program, "u_mvp"), 1, GL_TRUE, mvp)
        glBindTexture(GL_TEXTURE_2D, tex)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def draw_rect(self, x: float, y: float, w: float, h: float,
                  color: tuple) -> None:
        """Desenha um retangulo de cor solida (canto superior-esquerdo x, y)."""
        mvp = self._mvp(x, y, w, h)
        glUseProgram(self.color_program)
        glUniformMatrix4fv(glGetUniformLocation(self.color_program, "u_mvp"), 1, GL_TRUE, mvp)
        glUniform4f(glGetUniformLocation(self.color_program, "u_color"), *color)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def render(self, game: FlappyGame) -> None:
        glClearColor(0.47, 0.78, 0.91, 1.0)  # ceu azul claro
        glClear(GL_COLOR_BUFFER_BIT)
        c = self.cfg

        # --- fundo ---
        if self.tex_bg:
            self.draw_sprite(self.tex_bg, 0, 0, c.width, c.height)

        # --- canos ---
        # Na simulacao, gap e o centro vertical do vao.
        # Cano superior: y=0 ate gap - pipe_gap/2.
        # Cano inferior: gap + pipe_gap/2 ate height (pode ultrapassar -- e clipado).
        PIPE = (0.20, 0.75, 0.20, 1.0)  # verde
        for px, gap in game.pipes:
            top_h = gap - c.pipe_gap / 2   # altura do cano de cima
            bot_y = gap + c.pipe_gap / 2   # y de inicio do cano de baixo
            if self.tex_pipe:
                self.draw_sprite(self.tex_pipe, px, 0,     c.pipe_width, top_h)
                self.draw_sprite(self.tex_pipe, px, bot_y, c.pipe_width, c.height)
            else:
                self.draw_rect(px, 0,     c.pipe_width, top_h,    PIPE)
                self.draw_rect(px, bot_y, c.pipe_width, c.height, PIPE)

        # --- passaro ---
        bx = c.bird_x   - c.bird_size / 2
        by = game.bird_y - c.bird_size / 2
        if self.tex_bird:
            self.draw_sprite(self.tex_bird, bx, by, c.bird_size, c.bird_size)
        else:
            self.draw_rect(bx, by, c.bird_size, c.bird_size, (1.0, 0.88, 0.10, 1.0))
