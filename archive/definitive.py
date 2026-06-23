"""Flappy Bird — Definitive Edition.

Sequencia:
  1. Intro: GIF caveira.gif tela cheia -> flash branco -> rosto.png
  2. Menu:  rosto.png ao fundo + botoes DQN / GA / NEAT (OpenGL)
  3. Jogo:  fundo infernal, canos Impostoooo, contador de score,
            musica Feel Good Inc. (baixo volume) + som de pulo (ESQUIVO)

Audio: Windows MCI via ctypes (sem pygame, sem dependencias extras).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import time
import threading
from pathlib import Path

import glfw
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from ..config import Config
from . import glutils

# ---------------------------------------------------------------------------
# Diretorios de assets
# ---------------------------------------------------------------------------

_DEF_ASSETS = Path(__file__).resolve().parent.parent / "assets" / "definitive"
_STD_ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Shaders (duplicados aqui para manter o modulo autocontido)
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

# ---------------------------------------------------------------------------
# Audio via Windows MCI (ctypes, sem dependencias extras)
# ---------------------------------------------------------------------------

try:
    _winmm = ctypes.windll.winmm
    _HAS_MCI = True
except Exception:
    _winmm = None
    _HAS_MCI = False


def _mci(cmd: str) -> int:
    if not _HAS_MCI:
        return 0
    return _winmm.mciSendStringW(cmd, None, 0, None)


class _MciSound:
    """Encapsula um arquivo de audio reproduzivel via Windows MCI."""

    _id = 0

    def __init__(self, path: Path):
        self.alias = f"def_snd_{_MciSound._id}"
        _MciSound._id += 1
        self._open = False
        self._loop_thread: threading.Thread | None = None
        self._stop_loop = threading.Event()
        p = str(path).replace("\\", "/")
        if _HAS_MCI and path.exists():
            err = _mci(f'open "{p}" type mpegvideo alias {self.alias}')
            self._open = (err == 0)

    def play_once(self):
        if not self._open:
            return
        _mci(f"seek {self.alias} to start")
        _mci(f"play {self.alias}")

    def play_loop(self, volume: float = 0.25):
        """Toca em loop num thread em segundo plano."""
        if not self._open:
            return
        self.set_volume(volume)
        self._stop_loop.clear()

        def _loop():
            while not self._stop_loop.is_set():
                _mci(f"seek {self.alias} to start")
                _mci(f"play {self.alias} wait")   # bloqueia ate terminar
                # 'wait' retorna quando a musica acaba; loop continua

        self._loop_thread = threading.Thread(target=_loop, daemon=True)
        self._loop_thread.start()

    def stop(self):
        self._stop_loop.set()
        if self._open:
            _mci(f"stop {self.alias}")

    def set_volume(self, vol: float):
        """vol: 0.0 (silencio) a 1.0 (maximo)."""
        if not self._open:
            return
        v = int(max(0.0, min(1.0, vol)) * 1000)
        _mci(f"setaudio {self.alias} volume to {v}")

    def close(self):
        self.stop()
        if self._open:
            _mci(f"close {self.alias}")
            self._open = False


# ---------------------------------------------------------------------------
# Utilitarios de OpenGL
# ---------------------------------------------------------------------------

def _ortho(l: float, r: float, b: float, t: float) -> np.ndarray:
    m = np.identity(4, dtype=np.float32)
    m[0, 0] = 2 / (r - l)
    m[1, 1] = 2 / (t - b)
    m[2, 2] = -1.0
    m[0, 3] = -(r + l) / (r - l)
    m[1, 3] = -(t + b) / (t - b)
    return m


def _upload_rgba(arr: np.ndarray) -> int:
    """Envia array RGBA para uma textura OpenGL e devolve o id."""
    h, w = arr.shape[:2]
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, arr)
    return tex


def _load_gif_frames(path: Path) -> list[tuple[np.ndarray, float]]:
    """Extrai frames de um GIF com duracao em segundos por frame."""
    frames = []
    with Image.open(path) as gif:
        for frame in ImageSequence.Iterator(gif):
            dur = max(frame.info.get("duration", 80), 20) / 1000.0
            arr = np.array(frame.convert("RGBA"), dtype=np.uint8)
            frames.append((arr, dur))
    return frames


def _make_fiery_bg(W: int, H: int) -> np.ndarray:
    """Gera fundo infernal programaticamente: preto no topo, brasa na base."""
    rng = np.random.default_rng(7)
    noise = (rng.random((H, W)).astype(np.float32) * 22.0)

    t = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]   # (H,1) broadcast
    fire_t = np.clip((t - 0.58) / 0.42, 0.0, 1.0)             # 0 ate 58%, 1 no rodape

    R = np.clip(8.0  + fire_t * 205.0 + noise,        0, 255).astype(np.uint8)
    G = np.clip(3.0  + fire_t * 68.0  + noise * 0.15, 0, 255).astype(np.uint8)
    B = np.clip(12.0 - fire_t * 9.0   + noise * 0.05, 0, 255).astype(np.uint8)
    A = np.full((H, W), 255, dtype=np.uint8)

    return np.stack([R, G, B, A], axis=-1)


def _get_font(size: int):
    for p in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/verdana.ttf",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _text_tex(text: str, size: int = 40,
              fg: tuple = (255, 255, 255, 255),
              sh: tuple = (0, 0, 0, 200)) -> tuple[int, int, int]:
    """Renderiza texto com PIL e devolve (tex_id, largura, altura)."""
    font = _get_font(size)
    bb = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0] + 6, bb[3] - bb[1] + 6
    img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((2, 2), text, font=font, fill=sh)
    d.text((0, 0), text, font=font, fill=fg)
    return _upload_rgba(np.array(img, dtype=np.uint8)), tw, th


# ---------------------------------------------------------------------------
# Classe principal
# ---------------------------------------------------------------------------

class DefinitiveEdition:
    """Gerencia intro, menu e jogo da Definitive Edition."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.W = cfg.game.width
        self.H = cfg.game.height

        # ── GLFW + OpenGL ──────────────────────────────────────────────────
        if not glfw.init():
            raise RuntimeError("GLFW init falhou")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

        self.win = glfw.create_window(
            self.W, self.H, "Flappy Bird — Definitive Edition", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Falha ao criar janela")

        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        glViewport(0, 0, self.W, self.H)

        self._clicked = False
        glfw.set_mouse_button_callback(self.win, self._on_mouse)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # ── Shaders ────────────────────────────────────────────────────────
        self.prog_tex = glutils.create_program(_TEX_VERT, _TEX_FRAG)
        self.prog_col = glutils.create_program(_COL_VERT, _COL_FRAG)
        self.proj = _ortho(0, self.W, self.H, 0)
        self._setup_quad()

        # ── Texturas ───────────────────────────────────────────────────────
        # GIF de intro
        self.gif_frames: list[tuple[int, float]] = []
        gif_p = _DEF_ASSETS / "caveira.gif"
        if gif_p.exists():
            for arr, dur in _load_gif_frames(gif_p):
                self.gif_frames.append((_upload_rgba(arr), dur))

        # Rosto (tela cheia apos flash)
        self.tex_rosto: int | None = None
        rosto_p = _DEF_ASSETS / "rosto.png"
        if rosto_p.exists():
            self.tex_rosto = glutils.load_texture(rosto_p)

        # Cano Impostoooo
        self.tex_pipe: int | None = None
        for name in ("impostioooo.png", "Impostoooo.png", "impostoooo.png"):
            p = _DEF_ASSETS / name
            if p.exists():
                self.tex_pipe = glutils.load_texture(p)
                break

        # Passaro (reutiliza asset original)
        self.tex_bird: int | None = None
        bird_p = _STD_ASSETS / "bird.png"
        if bird_p.exists():
            self.tex_bird = glutils.load_texture(bird_p)

        # Fundo infernal (gerado proceduralmente)
        self.tex_fire = _upload_rgba(_make_fiery_bg(self.W, self.H))

        # ── Audio (Windows MCI) ────────────────────────────────────────────
        self.snd_jump  = _MciSound(_DEF_ASSETS / "jump.mp3")
        self.snd_music = _MciSound(_DEF_ASSETS / "music.mp3")

    # ── callbacks e helpers ────────────────────────────────────────────────

    def _on_mouse(self, win, btn, action, mods):
        if btn == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self._clicked = True

    def _setup_quad(self):
        verts = np.array([0,0,0,0, 1,0,1,0, 1,1,1,1, 0,1,0,1],
                         dtype=np.float32)
        idx = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)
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

    def _mvp(self, x: float, y: float, w: float, h: float) -> np.ndarray:
        m = np.identity(4, dtype=np.float32)
        m[0, 0] = w;  m[1, 1] = h
        m[0, 3] = x;  m[1, 3] = y
        return self.proj @ m

    def blit(self, tex: int, x: float, y: float, w: float, h: float):
        glUseProgram(self.prog_tex)
        glUniformMatrix4fv(
            glGetUniformLocation(self.prog_tex, "u_mvp"),
            1, GL_TRUE, self._mvp(x, y, w, h))
        glBindTexture(GL_TEXTURE_2D, tex)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def fill(self, x: float, y: float, w: float, h: float, color: tuple):
        glUseProgram(self.prog_col)
        glUniformMatrix4fv(
            glGetUniformLocation(self.prog_col, "u_mvp"),
            1, GL_TRUE, self._mvp(x, y, w, h))
        glUniform4f(glGetUniformLocation(self.prog_col, "u_color"), *color)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

    def _swap(self):
        glfw.swap_buffers(self.win)
        glfw.poll_events()

    def _closed(self) -> bool:
        return glfw.window_should_close(self.win)

    # ── Fase 1: Intro GIF + flash ──────────────────────────────────────────

    def phase_intro(self):
        # Toca o GIF frame a frame (max 8 segundos)
        if self.gif_frames:
            fi = 0
            frame_t = time.perf_counter()
            deadline = time.perf_counter() + 8.0

            while fi < len(self.gif_frames) and not self._closed() \
                    and time.perf_counter() < deadline:
                tex, dur = self.gif_frames[fi]
                glClearColor(0, 0, 0, 1)
                glClear(GL_COLOR_BUFFER_BIT)
                self.blit(tex, 0, 0, self.W, self.H)
                self._swap()
                if time.perf_counter() - frame_t >= dur:
                    fi += 1
                    frame_t = time.perf_counter()
                else:
                    time.sleep(0.005)

        if self._closed():
            return

        # Flash branco instantaneo (1 frame) depois revela rosto.png
        glClearColor(1, 1, 1, 1)
        glClear(GL_COLOR_BUFFER_BIT)
        self._swap()

        # Overlay branco desaparece em 0.5 s revelando rosto
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.5 and not self._closed():
            p = (time.perf_counter() - t0) / 0.5          # 0 → 1
            glClearColor(0, 0, 0, 1)
            glClear(GL_COLOR_BUFFER_BIT)
            if self.tex_rosto:
                self.blit(self.tex_rosto, 0, 0, self.W, self.H)
            self.fill(0, 0, self.W, self.H, (1, 1, 1, 1.0 - p))
            self._swap()

        # Pausa breve antes do menu aparecer
        time.sleep(0.4)

    # ── Fase 2: Menu ──────────────────────────────────────────────────────

    def phase_menu(self) -> str | None:
        algos = [("DQN", "dqn"), ("GA", "ga"), ("NEAT", "neat")]

        bw, bh = 138, 50
        gap = 18
        total_w = len(algos) * bw + (len(algos) - 1) * gap
        bx0 = (self.W - total_w) // 2
        by = int(self.H * 0.70)

        buttons = [
            (bx0 + i * (bw + gap), by, bw, bh, lbl, algo)
            for i, (lbl, algo) in enumerate(algos)
        ]

        lbl_texs = [
            _text_tex(lbl, 32, fg=(255, 255, 255, 255))
            for lbl, _ in algos
        ]
        title_tex, ttw, tth = _text_tex(
            "ESCOLHA O ALGORITMO", 24,
            fg=(255, 215, 40, 255), sh=(80, 40, 0, 200))

        self._clicked = False
        chosen = None

        while chosen is None and not self._closed():
            glClearColor(0, 0, 0, 1)
            glClear(GL_COLOR_BUFFER_BIT)

            if self.tex_rosto:
                self.blit(self.tex_rosto, 0, 0, self.W, self.H)

            # Velatura escura sobre o rosto para legibilidade
            self.fill(0, 0, self.W, self.H, (0, 0, 0, 0.40))

            # Titulo
            self.blit(title_tex,
                      (self.W - ttw) // 2, int(self.H * 0.61),
                      ttw, tth)

            mx, my = glfw.get_cursor_pos(self.win)

            for i, (bx, by_, bw_, bh_, lbl, algo) in enumerate(buttons):
                hov = bx <= mx <= bx + bw_ and by_ <= my <= by_ + bh_
                bg = (0.85, 0.22, 0.04, 0.90) if hov else (0.35, 0.05, 0.02, 0.82)
                self.fill(bx, by_, bw_, bh_, bg)
                # borda
                self.fill(bx,          by_,           bw_, 2,   (1, 1, 1, 0.85))
                self.fill(bx,          by_ + bh_ - 2, bw_, 2,   (1, 1, 1, 0.85))
                self.fill(bx,          by_,            2,  bh_,  (1, 1, 1, 0.85))
                self.fill(bx + bw_ - 2, by_,           2,  bh_,  (1, 1, 1, 0.85))
                # label
                tex, tw, th = lbl_texs[i]
                self.blit(tex,
                          bx + (bw_ - tw) // 2,
                          by_ + (bh_ - th) // 2,
                          tw, th)

            if self._clicked:
                self._clicked = False
                for bx, by_, bw_, bh_, lbl, algo in buttons:
                    if bx <= mx <= bx + bw_ and by_ <= my <= by_ + bh_:
                        chosen = algo
                        break

            self._swap()

        return chosen

    # ── Fase 3: Jogo ──────────────────────────────────────────────────────

    def phase_game(self, algo: str):
        from ..config import ROOT
        from ..checkpoints.manager import CheckpointManager
        from ..agent.dqn import DQNAgent
        from ..agent.genetic import GeneticAgent
        from ..agent.neat_agent import NeatAgent
        from ..game.simulation import FlappyGame

        runs_dir = ROOT / "runs" / algo
        mgr = CheckpointManager(runs_dir)

        tag = {"neat": "best_neat", "ga": "best_ga"}.get(algo, "best")
        best_p = runs_dir / f"{tag}.pt"
        if not best_p.exists():
            items = mgr.list_checkpoints()
            if not items:
                print(f"[Definitive] Sem checkpoints para {algo}. Treine primeiro.")
                return
            best_p = runs_dir / items[-1]["file"]

        payload = mgr.load(best_p)
        algo_type = payload.get("extra", {}).get("algo", "dqn")

        if algo_type == "ga":
            agent = GeneticAgent(self.cfg.state_size, self.cfg.n_actions)
        elif algo_type == "neat":
            agent = NeatAgent()
        else:
            agent = DQNAgent(self.cfg.state_size, self.cfg.n_actions,
                             self.cfg.train, device="cpu")
        agent.load_state_dict(payload["agent"])

        # Inicia musica de fundo em volume baixo
        self.snd_music.play_loop(volume=0.25)
        # Sobe levemente o volume do pulo (destaque sutil)
        self.snd_jump.set_volume(0.75)

        game = FlappyGame(self.cfg.game, np.random.default_rng(self.cfg.seed))
        state = game.reset()
        c = self.cfg.game

        score_tex: int | None = None
        score_tw = score_th = 0
        last_score = -1
        jump_cooldown = 0
        frame_time = 1.0 / self.cfg.fps

        while not self._closed():
            t0 = time.perf_counter()

            if game.alive:
                action = agent.act(state, greedy=True)

                # Som de pulo com cooldown para evitar sobreposicao
                if action == 1 and jump_cooldown <= 0:
                    self.snd_jump.play_once()
                    jump_cooldown = 10

                state, _, done = game.step(action)
                if done:
                    time.sleep(0.5)
                    state = game.reset()
                    last_score = -1

            if jump_cooldown > 0:
                jump_cooldown -= 1

            # Atualiza textura do score so quando muda
            if game.score != last_score:
                if score_tex is not None:
                    glDeleteTextures(1, [score_tex])
                score_tex, score_tw, score_th = _text_tex(
                    f"Canos: {game.score}", 36,
                    fg=(255, 240, 50, 255), sh=(0, 0, 0, 210))
                last_score = game.score

            # ── Renderizacao ───────────────────────────────────────────────
            glClearColor(0.04, 0.01, 0.01, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)

            # Fundo infernal
            self.blit(self.tex_fire, 0, 0, self.W, self.H)

            # Canos com Impostoooo (ou vermelho se textura ausente)
            for px, gap in game.pipes:
                top_h = gap - c.pipe_gap / 2
                bot_y = gap + c.pipe_gap / 2
                if self.tex_pipe:
                    self.blit(self.tex_pipe, px, 0,     c.pipe_width, top_h)
                    self.blit(self.tex_pipe, px, bot_y, c.pipe_width, c.height)
                else:
                    self.fill(px, 0,     c.pipe_width, top_h,    (0.8, 0.1, 0.0, 1.0))
                    self.fill(px, bot_y, c.pipe_width, c.height, (0.8, 0.1, 0.0, 1.0))

            # Passaro
            bx = c.bird_x - c.bird_size / 2
            by = game.bird_y - c.bird_size / 2
            if self.tex_bird:
                self.blit(self.tex_bird, bx, by, c.bird_size, c.bird_size)
            else:
                self.fill(bx, by, c.bird_size, c.bird_size, (1.0, 0.88, 0.10, 1.0))

            # Contador de score no canto superior esquerdo
            if score_tex:
                self.blit(score_tex, 10, 10, score_tw, score_th)

            self._swap()
            time.sleep(max(0.0, frame_time - (time.perf_counter() - t0)))

        self.snd_music.stop()

    # ── Entry point ────────────────────────────────────────────────────────

    def run(self):
        self.phase_intro()
        if not self._closed():
            algo = self.phase_menu()
            if algo and not self._closed():
                self.phase_game(algo)
        self.snd_music.close()
        self.snd_jump.close()
        glfw.terminate()


# ---------------------------------------------------------------------------
# Funcao publica
# ---------------------------------------------------------------------------

def run_definitive(cfg: Config) -> None:
    DefinitiveEdition(cfg).run()
