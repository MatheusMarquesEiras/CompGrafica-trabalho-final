"""Modo demonstracao: carrega checkpoint(s) e mostra a IA jogando.

run_demo       -> assiste a UM checkpoint.
run_evolution  -> reproduz varios checkpoints em sequencia ("ver evolucao").
Roda a MESMA simulacao do treino, so que a 60 FPS e desenhando na tela.
Suporta checkpoints de DQN e GA -- detecta o tipo pelo campo extra["algo"].
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from OpenGL.GL import glDeleteTextures

from ..config import Config
from ..game.simulation import FlappyGame
from ..agent.dqn import DQNAgent
from ..checkpoints.manager import CheckpointManager
from .window import Window
from .renderer import Renderer
from . import glutils


def _make_agent(cfg: Config, payload: dict):
    """Instancia o agente correto (DQN ou GA) a partir do checkpoint."""
    algo = payload.get("extra", {}).get("algo", "dqn")
    if algo == "ga":
        from ..agent.genetic import GeneticAgent
        agent = GeneticAgent(cfg.state_size, cfg.n_actions)
    elif algo == "neat":
        from ..agent.neat_agent import NeatAgent
        agent = NeatAgent()
    else:
        agent = DQNAgent(cfg.state_size, cfg.n_actions, cfg.train, device="cpu")
    agent.load_state_dict(payload["agent"])
    return agent


def run_demo(cfg: Config, checkpoint: str | Path) -> None:
    ckpt = CheckpointManager(cfg.runs_dir)
    payload = ckpt.load(checkpoint)
    agent = _make_agent(cfg, payload)
    algo = payload.get("extra", {}).get("algo", "dqn").upper()

    window = Window(cfg.game.width, cfg.game.height,
                    f"Flappy AI [{algo}] - demo")
    renderer = Renderer(cfg.game, cfg.assets_dir)
    game = FlappyGame(cfg.game, np.random.default_rng(cfg.seed))

    state = game.reset()
    frame_time = 1.0 / cfg.fps

    score_tex = score_tw = score_th = None
    last_score = -1

    while not window.should_close():
        start = time.perf_counter()
        if game.alive:
            action = agent.act(state, greedy=True)
            state, _, done = game.step(action)
            if done:
                time.sleep(0.6)
                state = game.reset()
                last_score = -1

        # Atualiza textura do score apenas quando muda
        if game.score != last_score:
            if score_tex is not None:
                glDeleteTextures(1, [score_tex])
            score_tex, score_tw, score_th = glutils.make_text_texture(
                f"Canos: {game.score}", 36,
                fg=(255, 245, 60, 255), sh=(0, 0, 0, 200))
            last_score = game.score

        renderer.render(game)
        if score_tex:
            renderer.draw_sprite(score_tex, 10, 10, score_tw, score_th)
        window.swap_and_poll()
        time.sleep(max(0.0, frame_time - (time.perf_counter() - start)))

    if score_tex is not None:
        glDeleteTextures(1, [score_tex])
    window.close()


def run_evolution(cfg: Config, seconds_each: float = 5.0) -> None:
    """Reproduz cada checkpoint 'gen_*' por alguns segundos, em ordem."""
    ckpt = CheckpointManager(cfg.runs_dir)
    sequence = ckpt.evolution_sequence()
    if not sequence:
        print("Nenhum checkpoint encontrado em", cfg.runs_dir)
        return

    window = Window(cfg.game.width, cfg.game.height, "Flappy AI - evolucao")
    renderer = Renderer(cfg.game, cfg.assets_dir)
    frame_time = 1.0 / cfg.fps

    info_tex = info_tw = info_th = None
    score_tex = score_tw = score_th = None
    last_score = -1

    for path in sequence:
        payload = ckpt.load(path)
        agent = _make_agent(cfg, payload)
        algo = payload.get("extra", {}).get("algo", "dqn").upper()
        gen  = payload["episode"]
        game = FlappyGame(cfg.game, np.random.default_rng(cfg.seed))
        state = game.reset()
        deadline = time.perf_counter() + seconds_each
        last_score = -1

        # Textura com geracao (atualiza uma vez por checkpoint)
        if info_tex is not None:
            glDeleteTextures(1, [info_tex])
        info_tex, info_tw, info_th = glutils.make_text_texture(
            f"{algo}  gen {gen}", 26,
            fg=(200, 200, 255, 255), sh=(0, 0, 0, 200))

        while time.perf_counter() < deadline and not window.should_close():
            if game.alive:
                action = agent.act(state, greedy=True)
                state, _, done = game.step(action)
                if done:
                    state = game.reset()
                    last_score = -1

            if game.score != last_score:
                if score_tex is not None:
                    glDeleteTextures(1, [score_tex])
                score_tex, score_tw, score_th = glutils.make_text_texture(
                    f"Canos: {game.score}", 36,
                    fg=(255, 245, 60, 255), sh=(0, 0, 0, 200))
                last_score = game.score

            renderer.render(game)
            if score_tex:
                renderer.draw_sprite(score_tex, 10, 10, score_tw, score_th)
            if info_tex:
                renderer.draw_sprite(info_tex, 10, 52, info_tw, info_th)
            window.swap_and_poll()

        if window.should_close():
            break

    for t in (info_tex, score_tex):
        if t is not None:
            glDeleteTextures(1, [t])
    window.close()
