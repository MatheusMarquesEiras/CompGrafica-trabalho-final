"""Menu grafico em OpenGL para o Flappy AI.

Abre uma janela 480x640 com duas telas:
  Tela 1 — escolha do algoritmo (DQN / GA / NEAT) + scores atuais
  Tela 2 — escolha da acao (Assistir / Evolucao / Treinar)

Uso:
    from flappy_ai.render.menu import run_menu
    result = run_menu(cfg)   # (algo, acao) ou None se a janela for fechada
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import glfw
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403

from ..config import Config, ROOT
from ..checkpoints.manager import CheckpointManager
from . import glutils

# ---------------------------------------------------------------------------
# Shaders (duplicados para manter o modulo autocontido)
# ---------------------------------------------------------------------------

_TEX_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
uniform mat4 u_mvp;
out vec2 uv;
void main() { uv = in_uv; gl_Position = u_mvp * vec4(in_pos, 0.0, 1.0); }
"""
_TEX_FRAG = """
#version 330 core
in vec2 uv;
uniform sampler2D u_tex;
out vec4 frag;
void main() { frag = texture(u_tex, uv); }
"""
_COL_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(in_pos, 0.0, 1.0); }
"""
_COL_FRAG = """
#version 330 core
uniform vec4 u_color;
out vec4 frag;
void main() { frag = u_color; }
"""

_ALGOS = ("dqn", "ga", "neat")
_LABELS = {"dqn": "DQN", "ga": "GA", "neat": "NEAT"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ortho(l, r, b, t) -> np.ndarray:
    m = np.identity(4, dtype=np.float32)
    m[0, 0] = 2 / (r - l);  m[1, 1] = 2 / (t - b);  m[2, 2] = -1.0
    m[0, 3] = -(r + l) / (r - l);  m[1, 3] = -(t + b) / (t - b)
    return m


def _algo_info(algo: str) -> dict:
    """Le o melhor score e total de episodios/geracoes treinadas."""
    d = ROOT / "runs" / algo
    if not d.exists():
        return {"best": None, "trained": 0}
    items = CheckpointManager(d).list_checkpoints()
    gens = [e for e in items if e["file"].startswith("gen_")]
    if not items:
        return {"best": None, "trained": 0}
    best = max(e["score"] for e in items)
    # O campo "episode" do ultimo gen_* e o total treinado
    trained = max((e["episode"] for e in gens), default=0)
    return {"best": best, "trained": trained}


# ---------------------------------------------------------------------------
# Classe do menu
# ---------------------------------------------------------------------------

class _MenuApp:
    W = 480
    H = 640

    def __init__(self, cfg: Config):
        self.cfg = cfg

        # ── GLFW + OpenGL ──────────────────────────────────────────────────
        if not glfw.init():
            raise RuntimeError("GLFW init falhou")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        self.win = glfw.create_window(self.W, self.H, "Flappy AI", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Falha ao criar janela do menu")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        glViewport(0, 0, self.W, self.H)

        self._click = False
        glfw.set_mouse_button_callback(self.win, self._on_mouse)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # ── Shaders + quad ─────────────────────────────────────────────────
        self.prog_tex = glutils.create_program(_TEX_VERT, _TEX_FRAG)
        self.prog_col = glutils.create_program(_COL_VERT, _COL_FRAG)
        self.proj = _ortho(0, self.W, self.H, 0)
        self._setup_quad()

        # ── Texturas de texto pre-renderizadas ─────────────────────────────
        self._bake_textures()

    # ── callbacks ──────────────────────────────────────────────────────────

    def _on_mouse(self, win, btn, action, mods):
        if btn == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self._click = True

    # ── setup OpenGL ───────────────────────────────────────────────────────

    def _setup_quad(self):
        verts = np.array([0,0,0,0, 1,0,1,0, 1,1,1,1, 0,1,0,1], dtype=np.float32)
        idx   = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)
        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)

    # ── renderizacao de texto ──────────────────────────────────────────────

    def _t(self, text, size, fg=(255,255,255,255), sh=(0,0,0,180)):
        return glutils.make_text_texture(text, size, fg, sh)

    def _bake_textures(self):
        """Pre-renderiza todos os textos como texturas OpenGL."""
        # Tela principal
        self.tx_title    = self._t("FLAPPY AI", 46,
                                   fg=(255, 235, 60, 255), sh=(80, 60, 0, 210))
        self.tx_subtitle = self._t("Selecione o algoritmo", 20,
                                   fg=(190, 195, 215, 255), sh=(0,0,0,0))

        # Cards dos algoritmos
        self.info = {a: _algo_info(a) for a in _ALGOS}
        self.tx_name = {}
        self.tx_info = {}
        for a in _ALGOS:
            inf = self.info[a]
            self.tx_name[a] = self._t(_LABELS[a], 32, fg=(255, 255, 255, 255))
            if inf["best"] is not None:
                unit = "episodios" if a == "dqn" else "geracoes"
                itxt = f"Melhor:  {inf['best']} canos      {inf['trained']} {unit} treinadas"
            else:
                itxt = "Sem treino — clique em Treinar primeiro"
            self.tx_info[a] = self._t(itxt, 17,
                                      fg=(140, 215, 140, 255), sh=(0,0,0,0))

        self.tx_exit = self._t("Sair", 24, fg=(200, 175, 175, 255))

        # Sub-menu
        self.tx_back = self._t("< Voltar", 20, fg=(185, 190, 215, 255))
        self.tx_actions = {
            "watch":  self._t("Assistir melhor checkpoint", 24),
            "evolve": self._t("Ver evolucao", 24),
            "train":  self._t("Treinar", 24),
        }
        self.tx_atitle = {
            a: self._t(_LABELS[a], 40, fg=(255, 235, 60, 255), sh=(80,60,0,210))
            for a in _ALGOS
        }
        self.tx_ascore = {}
        for a in _ALGOS:
            inf = self.info[a]
            if inf["best"] is not None:
                unit = "episodios" if a == "dqn" else "geracoes"
                stxt = f"Melhor: {inf['best']} canos   ({inf['trained']} {unit} treinadas)"
            else:
                stxt = "Sem treino — execute Treinar primeiro"
            self.tx_ascore[a] = self._t(stxt, 20,
                                        fg=(140, 215, 140, 255), sh=(0,0,0,0))

    # ── primitivas ─────────────────────────────────────────────────────────

    def _mvp(self, x, y, w, h):
        m = np.identity(4, dtype=np.float32)
        m[0,0] = w;  m[1,1] = h;  m[0,3] = x;  m[1,3] = y
        return self.proj @ m

    def _blit(self, tex_wh: tuple, x: float, y: float, center_x: bool = False):
        tex, tw, th = tex_wh
        if center_x:
            x = (self.W - tw) / 2
        glUseProgram(self.prog_tex)
        glUniformMatrix4fv(
            glGetUniformLocation(self.prog_tex, "u_mvp"), 1, GL_TRUE,
            self._mvp(x, y, tw, th))
        glBindTexture(GL_TEXTURE_2D, tex)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def _rect(self, x, y, w, h, color):
        glUseProgram(self.prog_col)
        glUniformMatrix4fv(
            glGetUniformLocation(self.prog_col, "u_mvp"), 1, GL_TRUE,
            self._mvp(x, y, w, h))
        glUniform4f(glGetUniformLocation(self.prog_col, "u_color"), *color)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def _hit(self, mx, my, x, y, w, h) -> bool:
        return x <= mx <= x + w and y <= my <= y + h

    def _card(self, x, y, w, h, mx, my) -> bool:
        """Desenha card com hover. Retorna True se cursor esta sobre ele."""
        hov = self._hit(mx, my, x, y, w, h)
        bg  = (0.20, 0.22, 0.34, 0.95) if hov else (0.11, 0.12, 0.20, 0.92)
        brd = (0.45, 0.46, 0.72, 0.88) if hov else (0.25, 0.26, 0.44, 0.72)
        self._rect(x,     y,     w, h,  bg)
        self._rect(x,     y,     w, 2,  brd)
        self._rect(x,     y+h-2, w, 2,  brd)
        self._rect(x,     y,     2, h,  brd)
        self._rect(x+w-2, y,     2, h,  brd)
        return hov

    def _btn(self, tex_wh, x, y, w, h, mx, my) -> bool:
        """Card com label centralizado. Retorna True se hover."""
        hov = self._card(x, y, w, h, mx, my)
        _, tw, th = tex_wh
        self._blit(tex_wh, x + (w - tw) / 2, y + (h - th) / 2)
        return hov

    def _swap(self):
        glfw.swap_buffers(self.win)
        glfw.poll_events()

    def _closed(self) -> bool:
        return glfw.window_should_close(self.win)

    # ── telas ──────────────────────────────────────────────────────────────

    def _screen_main(self, mx, my, clicked) -> str | None:
        glClearColor(0.07, 0.07, 0.11, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        self._blit(self.tx_title,    0, 22, center_x=True)
        self._blit(self.tx_subtitle, 0, 82, center_x=True)

        # Cards dos algoritmos
        cx, cw, ch, cgap = 30, 420, 88, 12
        y0 = 122
        result = None

        for i, a in enumerate(_ALGOS):
            cy = y0 + i * (ch + cgap)
            hov = self._card(cx, cy, cw, ch, mx, my)
            self._blit(self.tx_name[a], cx + 18, cy + 11)
            self._blit(self.tx_info[a], cx + 18, cy + 54)
            if result is None and clicked and hov:
                result = a

        # Botao Sair
        ex, ey, ew, eh = 180, 472, 120, 44
        self._btn(self.tx_exit, ex, ey, ew, eh, mx, my)
        if result is None and clicked and self._hit(mx, my, ex, ey, ew, eh):
            result = "exit"

        return result

    def _screen_sub(self, algo: str, mx, my, clicked) -> str | None:
        glClearColor(0.07, 0.07, 0.11, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        # Botao voltar
        bx, by_, bw, bh = 12, 12, 100, 34
        self._btn(self.tx_back, bx, by_, bw, bh, mx, my)

        # Titulo e info do algoritmo escolhido
        self._blit(self.tx_atitle[algo], 0, 62,  center_x=True)
        self._blit(self.tx_ascore[algo], 0, 116, center_x=True)

        # Botoes de acao
        ax, aw, ah, agap = 40, 400, 56, 15
        ay0 = 195
        action_keys = ("watch", "evolve", "train")
        result = None

        for i, act in enumerate(action_keys):
            ay = ay0 + i * (ah + agap)
            self._btn(self.tx_actions[act], ax, ay, aw, ah, mx, my)
            if result is None and clicked and self._hit(mx, my, ax, ay, aw, ah):
                result = act

        if result is None and clicked and self._hit(mx, my, bx, by_, bw, bh):
            result = "back"

        return result

    # ── loop ───────────────────────────────────────────────────────────────

    def run(self) -> tuple[str, str] | None:
        screen   = "main"
        selected = None

        while not self._closed():
            mx, my   = glfw.get_cursor_pos(self.win)
            clicked  = self._click
            self._click = False

            if screen == "main":
                r = self._screen_main(mx, my, clicked)
                if r == "exit":
                    break
                elif r is not None:
                    selected = r
                    screen   = "sub"
            else:
                r = self._screen_sub(selected, mx, my, clicked)
                if r == "back":
                    screen = "main"
                elif r is not None:
                    glfw.terminate()
                    return (selected, r)

            self._swap()

        glfw.terminate()
        return None


# ---------------------------------------------------------------------------
# API publica
# ---------------------------------------------------------------------------

def run_menu(cfg: Config) -> tuple[str, str] | None:
    """Abre o menu OpenGL e retorna (algo, acao) ou None se fechado."""
    return _MenuApp(cfg).run()
