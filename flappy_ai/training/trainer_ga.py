"""Loop de treino com Algoritmo Genetico (GA).

Cada 'geracao' avalia toda a populacao, seleciona os melhores, cruza e muta.
Parametros em cfg.ga (flappy_ai/config.py).
"""
from __future__ import annotations

import numpy as np

from ..config import Config
from ..agent.genetic import GeneticAgent, GeneticPopulation
from ..checkpoints.manager import CheckpointManager


def _resume(ckpt: CheckpointManager, pop: GeneticPopulation) -> int:
    sequence = ckpt.evolution_sequence()
    if not sequence:
        return 1
    payload = ckpt.load(sequence[-1])
    if payload.get("extra", {}).get("algo") != "ga":
        return 1
    seed_agent = GeneticAgent(pop.state_size, pop.n_actions, pop.hidden)
    seed_agent.load_state_dict(payload["agent"])
    pop.seed_from(seed_agent.get_weights())
    start = payload["episode"] + 1
    print(f"Retomando GA do checkpoint '{sequence[-1].name}' "
          f"(gen {payload['episode']}, score {payload['score']})")
    return start


def train_ga(cfg: Config) -> None:
    g = cfg.ga
    rng = np.random.default_rng(cfg.seed)
    pop = GeneticPopulation(
        pop_size=g.pop_size,
        state_size=cfg.state_size,
        n_actions=cfg.n_actions,
        elite_frac=g.elite_frac,
        mutation_std=g.mutation_std,
        rng=rng,
    )
    ckpt = CheckpointManager(cfg.runs_dir)

    start_gen = _resume(ckpt, pop)
    index = ckpt.list_checkpoints()
    best_score = max((e["score"] for e in index), default=-1)

    print(f"GA | pop={g.pop_size} | elite={pop.elite_k} | "
          f"mut={g.mutation_std} | gen {start_gen} -> {g.generations}")

    for gen in range(start_gen, g.generations + 1):
        fitnesses = pop.evaluate(cfg.game, cfg.seed)
        best_fit  = int(max(fitnesses))
        mean_fit  = float(np.mean(fitnesses))
        best_agent = pop.best(fitnesses)

        if best_fit > best_score:
            best_score = best_fit
            ckpt.save(best_agent, gen, best_fit,
                      extra={"algo": "ga"}, tag="best_ga")

        if gen % g.checkpoint_every == 0:
            ckpt.save(best_agent, gen, best_fit, extra={"algo": "ga"})
            print(f"gen {gen:4d} | melhor {best_fit:3d} | "
                  f"media {mean_fit:4.1f} | best_ever {best_score:3d}")

        pop.evolve(fitnesses)

    print("Treino GA concluido. Checkpoints em:", cfg.runs_dir)
