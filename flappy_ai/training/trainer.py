"""Loop de treino headless: roda partidas o mais rapido possivel, preenche o
replay buffer, treina o DQN e salva checkpoints periodicamente.
NAO importa nada de OpenGL -- por isso roda em alta velocidade.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..game.simulation import FlappyGame
from ..agent.dqn import DQNAgent
from ..agent.replay_buffer import ReplayBuffer
from ..checkpoints.manager import CheckpointManager

# Arquivo temporario criado ao interromper com Ctrl+C.
# Nao entra no index.json e e apagado no proximo gen_* salvo.
_INTERRUPTED = "_interrupted.pt"


def _save_interrupted(runs_dir: Path, agent: DQNAgent, episode: int, score: int) -> None:
    payload = {"agent": agent.state_dict(), "episode": episode, "score": score}
    torch.save(payload, runs_dir / _INTERRUPTED)


def _resume(ckpt: CheckpointManager, agent: DQNAgent) -> int:
    """Carrega o checkpoint mais recente e retorna o proximo episodio."""
    interrupted = ckpt.runs_dir / _INTERRUPTED

    # Interrupcao anterior tem prioridade sobre gen_* (e mais recente).
    if interrupted.exists():
        payload = ckpt.load(interrupted)
        agent.load_state_dict(payload["agent"])
        start = payload["episode"] + 1
        print(f"Retomando de interrupcao no ep {payload['episode']} "
              f"(eps {agent.epsilon:.3f})")
        return start

    sequence = ckpt.evolution_sequence()
    if not sequence:
        return 1

    payload = ckpt.load(sequence[-1])
    agent.load_state_dict(payload["agent"])
    start = payload["episode"] + 1
    print(f"Retomando do checkpoint '{sequence[-1].name}' "
          f"(ep {payload['episode']}, score {payload['score']}, "
          f"eps {agent.epsilon:.3f})")
    return start


def train(cfg: Config) -> None:
    rng = np.random.default_rng(cfg.seed)
    game = FlappyGame(cfg.game, rng)
    agent = DQNAgent(cfg.state_size, cfg.n_actions, cfg.train)
    buffer = ReplayBuffer(cfg.train.buffer_size)
    ckpt = CheckpointManager(cfg.runs_dir)
    interrupted_path = cfg.runs_dir / _INTERRUPTED

    start_episode = _resume(ckpt, agent)

    index = ckpt.list_checkpoints()
    best_score = max((e["score"] for e in index), default=-1)

    print(f"Treinando em: {agent.device} | ep {start_episode} -> {cfg.train.episodes}")

    episode = start_episode
    try:
        for episode in range(start_episode, cfg.train.episodes + 1):
            state = game.reset()
            done = False

            while not done:
                action = agent.act(state)
                next_state, reward, done = game.step(action)
                buffer.push(state, action, reward, next_state, done)
                state = next_state

                if len(buffer) >= cfg.train.min_buffer:
                    agent.learn(buffer.sample(cfg.train.batch_size))
                    agent.decay_epsilon()

            if game.score > best_score:
                best_score = game.score
                ckpt.save(agent, episode, game.score, tag="best")

            if episode % cfg.train.checkpoint_every == 0:
                ckpt.save(agent, episode, game.score)
                print(f"ep {episode:6d} | score {game.score:3d} | "
                      f"best {best_score:3d} | eps {agent.epsilon:.3f}")
                # Apaga o checkpoint intermediario: ja temos um gen_* mais recente.
                if interrupted_path.exists():
                    interrupted_path.unlink()
                    print(f"           | checkpoint intermediario removido.")

    except KeyboardInterrupt:
        _save_interrupted(cfg.runs_dir, agent, episode, game.score)
        print(f"\n\nTreino pausado no ep {episode}.")
        print(f"Estado salvo em '{_INTERRUPTED}'.")
        print("Rode 'python main.py train' novamente para continuar.\n")
        return

    print("Treino concluido. Checkpoints em:", cfg.runs_dir)
