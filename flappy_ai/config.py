"""Configuracoes centrais do projeto.

Um unico lugar para todos os hiperparametros: jogo, DQN, GA e NEAT.
Tanto o treino quanto a demonstracao leem daqui.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Raiz do repositorio (.../consulta)
ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR   = ROOT / "runs"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


# ---------------------------------------------------------------------------
# Jogo
# ---------------------------------------------------------------------------

@dataclass
class GameConfig:
    width: int         = 480     # largura logica do mundo
    height: int        = 640     # altura logica do mundo
    gravity: float     = 0.5    # aceleracao para baixo por frame
    flap_impulse: float = -8.0  # velocidade aplicada ao pular (y cresce p/ baixo)
    pipe_gap: float    = 150.0  # tamanho do vao entre os canos
    pipe_spacing: float = 220.0 # distancia horizontal entre canos
    pipe_speed: float  = 3.0    # velocidade com que os canos vem para a esquerda
    pipe_width: float  = 70.0
    bird_x: float      = 120.0  # x fixo do passaro (so o mundo se move)
    bird_size: float   = 30.0   # lado da caixa de colisao do passaro


# ---------------------------------------------------------------------------
# DQN (Deep Q-Network)
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    episodes: int        = 100_000  # total de partidas jogadas
    gamma: float         = 0.99     # fator de desconto de recompensa futura
    lr: float            = 1e-3     # learning rate do otimizador Adam
    batch_size: int      = 128      # amostras do buffer por passo de treino
    buffer_size: int     = 100_000  # capacidade maxima do replay buffer
    min_buffer: int      = 1_000    # minimo no buffer antes de comecar a treinar
    target_sync: int     = 500      # passos entre copia policy_net -> target_net
    epsilon_start: float = 1.0      # exploracao inicial (100% aleatorio)
    epsilon_end: float   = 0.02     # exploracao minima (2% aleatorio)
    epsilon_decay: int   = 100_000  # passos ate chegar no epsilon_end
    checkpoint_every: int = 1_000   # episodios entre cada gen_*.pt salvo


# ---------------------------------------------------------------------------
# GA (Algoritmo Genetico)
# ---------------------------------------------------------------------------

@dataclass
class GAConfig:
    generations: int      = 1000   # total de geracoes
    pop_size: int         = 50    # individuos por geracao
    elite_frac: float     = 0.20  # fracao que sobrevive intacta (elitismo)
    mutation_std: float   = 0.10  # desvio padrao do ruido gaussiano na mutacao
    checkpoint_every: int = 10    # geracoes entre cada gen_*.pt salvo


# ---------------------------------------------------------------------------
# NEAT (NeuroEvolution of Augmenting Topologies)
# ---------------------------------------------------------------------------

@dataclass
class NEATConfig:
    generations: int       = 1000   # total de geracoes
    pop_size: int          = 50    # individuos por geracao
    checkpoint_every: int  = 10    # geracoes entre cada gen_*.pt salvo
    max_stagnation: int    = 20    # geracoes sem melhora antes de extinguir especie

    # Evolucao de conexoes e nos (topologia)
    conn_add_prob: float    = 0.50  # chance de adicionar uma conexao
    conn_delete_prob: float = 0.20  # chance de remover uma conexao
    node_add_prob: float    = 0.20  # chance de adicionar um no oculto
    node_delete_prob: float = 0.20  # chance de remover um no oculto

    # Evolucao de pesos
    weight_mutate_rate: float  = 0.80  # chance de mutar um peso
    weight_mutate_power: float = 0.50  # magnitude da mutacao de peso
    weight_replace_rate: float = 0.10  # chance de substituir o peso por um novo aleatorio

    # Especiacao
    compatibility_threshold: float = 3.0  # distancia genetica para separar especies


# ---------------------------------------------------------------------------
# Config principal
# ---------------------------------------------------------------------------

@dataclass
class Config:
    seed: int = 42               # MESMA semente => mesmos canos => demos comparaveis
    game:  GameConfig  = field(default_factory=GameConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ga:    GAConfig    = field(default_factory=GAConfig)
    neat:  NEATConfig  = field(default_factory=NEATConfig)
    runs_dir:   Path   = RUNS_DIR
    assets_dir: Path   = ASSETS_DIR
    fps: int = 60                # usado so no modo demo (no treino roda livre)

    # Dimensoes do estado/acao -- compartilhadas pelos tres algoritmos.
    state_size: int = 3          # [dy ate o vao, dx ate o cano, velocidade]
    n_actions: int  = 2          # 0 = nao pular, 1 = pular
