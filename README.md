# Como IAs aprendem?

Projeto da disciplina de **Computação Gráfica** — um clone de Flappy Bird renderizado em **OpenGL** (GLFW + PyOpenGL) onde três algoritmos de IA aprendem a jogar do zero, cada um com uma estratégia diferente.

## O que o projeto faz

O jogo roda como uma simulação headless de alta velocidade durante o treino, e a 60 FPS com gráficos OpenGL durante as demonstrações. Três abordagens de IA foram implementadas e podem ser comparadas lado a lado:

| Algoritmo | Estratégia | Descrição |
|-----------|-----------|-----------|
| **DQN** | Aprendizado por reforço | Rede neural (PyTorch) que aprende quais ações rendem mais recompensa a longo prazo usando a equação de Bellman |
| **GA** | Algoritmo Genético | Evolui uma população de redes neurais por seleção, elitismo e mutação gaussiana |
| **NEAT** | NeuroEvolution of Augmenting Topologies | Evolui simultaneamente os pesos *e a topologia* da rede, começando com conexões simples |

O estado do jogo é representado por 3 valores: distância vertical até o vão do cano, distância horizontal até o próximo cano, e velocidade vertical do pássaro. A IA decide a cada frame se pula ou não.

Todos os checkpoints são salvos com uma semente fixa, então a sequência de canos é idêntica entre treino e demo — a melhora da IA fica visualmente clara, sem interferência da aleatoriedade dos canos.

## Estrutura do projeto

```
consulta/
├── main.py                        # ponto de entrada: menu interativo e CLI
├── pyproject.toml
├── runs/                          # checkpoints gerados (ignorados pelo git)
│   ├── dqn/                       # gen_1000.pt, ..., best.pt, index.json
│   ├── ga/                        # gen_0010.pt, ..., best_ga.pt
│   └── neat/                      # gen_0010.pt, ..., best_neat.pt
└── flappy_ai/
    ├── config.py                  # todos os hiperparâmetros em um só lugar
    ├── neat.cfg                   # configuração extra do NEAT
    ├── game/
    │   └── simulation.py          # jogo puro (NumPy), sem OpenGL
    ├── agent/
    │   ├── base.py                # interface Agent comum aos três algoritmos
    │   ├── dqn.py                 # QNetwork + DQNAgent (PyTorch, GPU)
    │   ├── genetic.py             # agente do Algoritmo Genético
    │   ├── neat_agent.py          # agente NEAT
    │   └── replay_buffer.py       # memória de experiências (DQN)
    ├── training/
    │   ├── trainer.py             # loop de treino DQN (headless)
    │   ├── trainer_ga.py          # loop de treino GA
    │   └── trainer_neat.py        # loop de treino NEAT
    ├── checkpoints/
    │   └── manager.py             # salvar/carregar + index.json
    ├── render/
    │   ├── window.py              # janela GLFW + contexto OpenGL
    │   ├── glutils.py             # shaders e carregamento de textura (Pillow)
    │   ├── renderer.py            # desenha o estado do jogo com OpenGL
    │   └── demo.py                # modo demo e reprodução da evolução
    └── assets/                    # bird.png, pipe.png, background.png
```

## Pré-requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (gerenciador de pacotes)
- GPU NVIDIA com CUDA 12.8 (recomendado; funciona em CPU também, mas o treino DQN é mais lento)

## Instalação

```bash
# Instala todas as dependências (incluindo PyTorch com CUDA 12.8)
uv sync
```

O `pyproject.toml` já aponta o índice correto do PyTorch para CUDA 12.8. Se sua GPU usa uma versão diferente de CUDA, edite `pyproject.toml` e rode `uv sync` novamente.

## Como rodar

### Menu interativo (recomendado)

```bash
uv run python main.py
```

O menu permite escolher o algoritmo e, para cada um, treinar, assistir ao melhor checkpoint ou reproduzir a evolução geração a geração.

### Linha de comando

```bash
# Treinar (sem janela, modo rápido)
uv run python main.py train --algo dqn
uv run python main.py train --algo ga
uv run python main.py train --algo neat

# Assistir a um checkpoint específico
uv run python main.py demo --checkpoint runs/dqn/best.pt

# Reproduzir a evolução (todos os checkpoints em sequência)
uv run python main.py evolve --algo dqn
uv run python main.py evolve --algo ga
uv run python main.py evolve --algo neat
```

### Sprites (opcional)

Coloque os arquivos `bird.png`, `pipe.png` e `background.png` em `flappy_ai/assets/` para habilitar os sprites na renderização OpenGL.

## Disciplina

Projeto desenvolvido para a disciplina de **Computação Gráfica** — demonstra o uso de OpenGL (GLFW + PyOpenGL + shaders GLSL) integrado a técnicas de inteligência artificial para mostrar, visualmente, como diferentes algoritmos aprendem a resolver um mesmo problema ao longo de gerações.
