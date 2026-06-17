"""Loop de treino com NEAT (NeuroEvolution of Augmenting Topologies).

O neat.cfg e gerado dinamicamente a partir de cfg.neat (flappy_ai/config.py),
entao todos os hiperparametros ficam em um unico lugar.
"""
from __future__ import annotations

from pathlib import Path

import neat
import numpy as np

from ..config import Config, NEATConfig
from ..game.simulation import FlappyGame
from ..agent.neat_agent import NeatAgent
from ..checkpoints.manager import CheckpointManager


def _write_neat_cfg(n: NEATConfig, state_size: int, path: Path) -> None:
    """Gera o arquivo neat.cfg a partir dos valores de NEATConfig."""
    path.write_text(f"""\
[NEAT]
fitness_criterion      = max
fitness_threshold      = 10000
no_fitness_termination = False
pop_size               = {n.pop_size}
reset_on_extinction    = False

[DefaultGenome]
activation_default      = tanh
activation_mutate_rate  = 0.0
activation_options      = tanh
aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum
bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob           = {n.conn_add_prob}
conn_delete_prob        = {n.conn_delete_prob}
enabled_default         = True
enabled_mutate_rate     = 0.01
feed_forward            = True
initial_connection      = full_direct
node_add_prob           = {n.node_add_prob}
node_delete_prob        = {n.node_delete_prob}
num_hidden              = 0
num_inputs              = {state_size}
num_outputs             = 1
response_init_mean      = 1.0
response_init_stdev     = 0.0
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0
weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_max_value        = 30.0
weight_min_value        = -30.0
weight_mutate_power     = {n.weight_mutate_power}
weight_mutate_rate      = {n.weight_mutate_rate}
weight_replace_rate     = {n.weight_replace_rate}

[DefaultSpeciesSet]
compatibility_threshold = {n.compatibility_threshold}

[DefaultStagnation]
species_fitness_func    = max
max_stagnation          = {n.max_stagnation}
species_elitism         = 2

[DefaultReproduction]
elitism                 = 2
survival_threshold      = 0.2
""")


def train_neat(cfg: Config) -> None:
    n = cfg.neat

    # Gera o neat.cfg no diretorio de runs (um por experimento).
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    neat_cfg_path = cfg.runs_dir / "neat.cfg"
    _write_neat_cfg(n, cfg.state_size, neat_cfg_path)

    neat_config = neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        str(neat_cfg_path),
    )

    ckpt = CheckpointManager(cfg.runs_dir)

    # Retomar do ultimo checkpoint neat-python (estado completo da populacao).
    neat_ckpts = sorted(cfg.runs_dir.glob("neat-pop-*"))
    if neat_ckpts:
        print(f"Retomando NEAT de '{neat_ckpts[-1].name}'...")
        population = neat.Checkpointer.restore_checkpoint(str(neat_ckpts[-1]))
        remaining = max(1, n.generations - population.generation)
    else:
        population = neat.Population(neat_config)
        remaining = n.generations

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())
    population.add_reporter(neat.Checkpointer(
        generation_interval=n.checkpoint_every,
        time_interval_seconds=None,
        filename_prefix=str(cfg.runs_dir / "neat-pop-"),
    ))

    index = ckpt.list_checkpoints()
    best_score = max((e["score"] for e in index), default=-1)

    def eval_genomes(genomes, config):
        nonlocal best_score

        for _, genome in genomes:
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            game = FlappyGame(cfg.game, np.random.default_rng(cfg.seed))
            state = game.reset()
            while game.alive:
                out = net.activate(state.tolist())
                state, _, _ = game.step(1 if out[0] > 0.0 else 0)
            genome.fitness = float(game.score)

        gen = population.generation
        best_genome = max((g for _, g in genomes), key=lambda g: g.fitness)
        best_fit = int(best_genome.fitness)

        if best_fit > best_score:
            best_score = best_fit
            ckpt.save(NeatAgent(best_genome, config), gen, best_fit,
                      extra={"algo": "neat"}, tag="best_neat")

        if gen % n.checkpoint_every == 0:
            ckpt.save(NeatAgent(best_genome, config), gen, best_fit,
                      extra={"algo": "neat"})

    winner = population.run(eval_genomes, remaining)
    ckpt.save(NeatAgent(winner, neat_config),
              n.generations, int(winner.fitness or 0),
              extra={"algo": "neat"})
    print("Treino NEAT concluido. Checkpoints em:", cfg.runs_dir)
