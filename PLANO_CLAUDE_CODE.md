# Plano de implementação para o Claude Code — Flappy AI (DQN + OpenGL)

> **Objetivo:** clone de Flappy Bird renderizado em OpenGL (GLFW + PyOpenGL) onde uma IA
> aprende a jogar com **Deep Q-Network (PyTorch)**. Dois modos: **treinar sem desenhar nada**
> (headless, rápido) e **assistir / reproduzir checkpoints** para mostrar a evolução da IA
> geração a geração.

## 0. Como usar este documento
Este é o plano completo de construção. Já existe um esqueleto pronto (`consulta_skeleton.zip`)
com a maior parte do código — use-o como base. Se for construir do zero, as seções **3** e **5**
trazem a estrutura e a especificação de cada arquivo com detalhe suficiente. Implemente na ordem
da seção **6** e valide cada fase com os comandos indicados.

---

## 1. Restrições (obrigatórias)
- **Gerenciador de pacotes: `uv`.** Usar `uv add`, `uv sync`, `uv run`. **Não** usar `pip` direto.
- **GPU: NVIDIA RTX 4070, CUDA 12.8.** O PyTorch deve vir do índice **`cu128`**.
- **Python ≥ 3.12.**
- Dependências: `glfw`, `numpy`, `pillow`, `pyopengl`, `pyopengl-accelerate`, `torch`.
- O **treino roda headless** (sem janela). O import de OpenGL deve ser **preguiçoso** (só no modo
  demo), para o treino funcionar em máquinas/servidores sem display.

## 2. Decisões de arquitetura (não violar)
1. **Simulação separada da renderização.** `game/simulation.py` é NumPy puro e **não importa
   OpenGL**. O mesmo código de jogo roda no treino (o mais rápido possível) e na demo (60 FPS).
2. **DQN via PyTorch**, atrás de uma interface `Agent` abstrata — assim dá para plugar outro
   algoritmo (ex.: NEAT) depois, sem mexer no treino/demo.
3. **Checkpoints são a ponte** entre os modos: o treino **escreve**, a demo **lê**. Cada um é um
   `.pt` pequeno, mais um `index.json` navegável.
4. **Determinismo:** a semente (`config.seed`) fixa a sequência de canos. Toda geração enfrenta a
   **mesma fase** → a evolução fica comparável e a demo roda igual toda vez.

## 3. Estrutura de arquivos (alvo)
```
consulta/
├── main.py                      # ponto de entrada: menu / train / demo / evolve
├── pyproject.toml
├── runs/                        # checkpoints gerados (gen_0050.pt, ..., best.pt, index.json)
└── flappy_ai/
    ├── config.py                # hiperparâmetros, caminhos e a SEMENTE
    ├── game/
    │   └── simulation.py        # o jogo puro (NumPy), headless — peça compartilhada
    ├── agent/
    │   ├── base.py              # interface Agent (permite plugar NEAT etc.)
    │   ├── dqn.py               # QNetwork + DQNAgent (PyTorch, usa a GPU)
    │   └── replay_buffer.py     # memória de experiências
    ├── training/
    │   └── trainer.py           # loop de treino headless
    ├── checkpoints/
    │   └── manager.py           # salvar/carregar + index.json
    ├── render/
    │   ├── window.py            # janela GLFW + contexto OpenGL 3.3 core
    │   ├── glutils.py           # shaders + carregar textura (Pillow)
    │   ├── renderer.py          # desenha o estado do jogo  ← principal implementação
    │   └── demo.py              # modo demo e "ver evolução"
    └── assets/                  # bird.png, pipe.png, background.png (opcional)
```

---

## 4. Setup do ambiente com uv + CUDA 12.8

### 4.1. Registrar o índice do PyTorch no `pyproject.toml`
Manter as demais dependências como já estão e **adicionar** `torch` + o índice `cu128`:

```toml
[project]
# ... (name, version, requires-python = ">=3.12", e as deps existentes) ...
dependencies = [
    "glfw>=2.7.0",
    "numpy>=2.0.0",
    "pillow>=10.0.0",
    "pyopengl>=3.1.7",
    "pyopengl-accelerate>=3.1.7",
    "torch>=2.7.0",            # versão mínima; o índice cu128 define o build
]

# Índice oficial do PyTorch para CUDA 12.8
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

# Roteia o torch para esse índice (e não para o PyPI)
[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
```

> Se um dia precisar rodar também em macOS/CPU, troque a linha do source para usar um *marker*,
> caindo no PyPI fora de Linux/Windows:
> ```toml
> torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]
> ```

### 4.2. Instalar e verificar
```bash
uv sync
uv run python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```
**Esperado:** imprime a versão do torch e `CUDA: True`. Se vier `False`, conferir o driver NVIDIA
e a URL do índice.

> Alternativa rápida (só na interface pip do uv, sem editar o pyproject):
> `uv pip install torch --torch-backend=cu128` (ou `--torch-backend=auto`). Para o fluxo de
> projeto com lock, prefira a configuração da seção 4.1.

---

## 5. Especificação por arquivo
*(O esqueleto já traz tudo abaixo pronto, exceto o `render()` do renderer. Use isto para
implementar do zero ou para conferir.)*

### `flappy_ai/config.py`
Dataclasses `GameConfig`, `TrainConfig`, `Config`. Centraliza dimensões do mundo, física,
hiperparâmetros de treino, caminhos (`runs/`, `assets/`), `seed`, `state_size=3`, `n_actions=2`,
`fps=60`.

### `flappy_ai/game/simulation.py`
Classe `FlappyGame(cfg: GameConfig, rng: np.random.Generator)`:
- `reset() -> np.ndarray`
- `step(action: int) -> tuple[state, reward, done]`
- `get_state() -> np.ndarray` = `[dy até o centro do vão, dx até o próximo cano, vy]`, normalizado.
- Física: pular aplica `flap_impulse`; gravidade soma a cada frame; canos rolam à esquerda; recicla o cano que sai da tela criando um novo no fim.
- Recompensa: `+0.1` por frame vivo, `+1.0` ao passar um cano, `-1.0` ao morrer.
- Colisão: AABB com os canos + chão/teto.
- **Não importa OpenGL.**

### `flappy_ai/agent/base.py`
ABC `Agent`: `act(state, greedy=False) -> int`, `state_dict() -> dict`, `load_state_dict(state)`.

### `flappy_ai/agent/replay_buffer.py`
`ReplayBuffer(capacity)`: `push(s,a,r,s',done)`, `sample(batch_size) -> tupla de np.arrays`, `__len__`.

### `flappy_ai/agent/dqn.py`
- `QNetwork(state_size, n_actions, hidden=128)`: MLP com 2 camadas ocultas ReLU.
- `DQNAgent(Agent)`: mantém `policy_net`, `target_net`, `optimizer` (Adam), `epsilon`, `learn_steps`;
  `device = "cuda"` se disponível.
  - `act`: ε-greedy (exploração), salvo `greedy=True` (usado na demo).
  - `learn(batch) -> loss`: alvo `r + γ·max_a' Q_target(s',a')·(1-done)`, `smooth_l1_loss`,
    sincroniza `target_net` a cada `target_sync` passos.
  - `decay_epsilon()`.
  - `state_dict`/`load_state_dict` (policy, optimizer, epsilon, learn_steps).

### `flappy_ai/checkpoints/manager.py`
`CheckpointManager(runs_dir)`:
- `save(agent, episode, score, extra=None, tag=None) -> Path` → nome `gen_XXXX.pt` (ou a `tag`,
  ex.: `best`); atualiza `index.json`.
- `load(path) -> dict` (com `map_location="cpu"`).
- `list_checkpoints() -> list[dict]` (do index).
- `evolution_sequence() -> list[Path]` (só os `gen_*`, em ordem cronológica).

### `flappy_ai/training/trainer.py`
`train(cfg)`: cria sim + agente + buffer + manager; roda `cfg.train.episodes`; a cada passo
`act → step → buffer.push → learn` (depois de `min_buffer`) `→ decay_epsilon`; salva `best` quando
bate recorde e um checkpoint a cada `checkpoint_every`; loga progresso. **Não importa OpenGL.**

### `flappy_ai/render/window.py`
`Window(width, height, title)`: inicializa GLFW, contexto **3.3 core**, v-sync; métodos
`should_close`, `swap_and_poll`, `key_pressed`, `close`.

### `flappy_ai/render/glutils.py`
`compile_shader`, `create_program(vertex_src, fragment_src)`, `load_texture(path)` (Pillow → RGBA →
flip vertical → textura GL). Inclui os shaders de textura (`VERTEX_SRC`, `FRAGMENT_SRC`).

### `flappy_ai/render/renderer.py`  ← **PRINCIPAL TRABALHO DE IMPLEMENTAÇÃO**
`Renderer(cfg: GameConfig, assets_dir=None)`. Já vem com `ortho()`, o VAO de um quad unitário e
`draw_sprite(tex, x, y, w, h)`. **Implementar:**

1. **Render por cor sólida (funciona sem imagens):** criar um **segundo** programa de shader com
   cor uniforme e um método `draw_rect(x, y, w, h, color)`. Em `render(game)`, desenhar: fundo via
   `glClearColor`, cada cano (dois retângulos verdes — o de baixo de `0` a `gap - pipe_gap/2` e o
   de cima de `gap + pipe_gap/2` até `height`) e o pássaro (retângulo amarelo). Isso deixa a demo
   **rodável imediatamente**, antes de ter qualquer PNG.
2. **(Opcional)** Se houver PNGs em `assets/`, carregar com `glutils.load_texture` e usar
   `draw_sprite` no lugar dos retângulos.
3. **Atenção à matriz:** usar `glUniformMatrix4fv(loc, 1, GL_TRUE, mvp)` com `mvp = self.proj @ model`
   (arrays `float32`). NumPy é row-major e o OpenGL espera column-major — daí o `GL_TRUE`.

Shaders de cor para o `draw_rect`:
```glsl
// vertex
#version 330 core
layout(location = 0) in vec2 in_pos;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(in_pos, 0.0, 1.0); }
```
```glsl
// fragment
#version 330 core
uniform vec4 u_color;
out vec4 frag;
void main() { frag = u_color; }
```

### `flappy_ai/render/demo.py`
- `run_demo(cfg, checkpoint)`: carrega o checkpoint → `DQNAgent` (device `cpu`) → abre janela +
  renderer → roda a sim a 60 FPS com `agent.act(state, greedy=True)`; ao morrer, pausa breve e
  reinicia. Cria a sim com `np.random.default_rng(cfg.seed)` (mesma fase do treino).
- `run_evolution(cfg, seconds_each=5.0)`: para cada `gen_*` de `evolution_sequence()`, carrega o
  agente e joga `seconds_each` segundos, imprimindo a geração.
- *(Stretch: desenhar na tela "Geração N" e o score atual.)*

### `main.py`
`argparse` com subcomandos `train`, `demo --checkpoint`, `evolve`; sem argumentos, abre
`interactive_menu` (1 treinar, 2 assistir a um checkpoint listado pelo index, 3 ver evolução,
0 sair). O import de OpenGL fica **dentro** das funções de demo (lazy).

---

## 6. Fases de implementação (checklist)

- [ ] **Fase 0 — Ambiente.** Configurar o índice `cu128` no `pyproject.toml`, rodar `uv sync` e
      verificar `torch.cuda.is_available() == True`.
- [ ] **Fase 1 — Núcleo sem gráfico.** `config.py`, `game/simulation.py`, `agent/*`,
      `checkpoints/manager.py`, `training/trainer.py`, `main.py`.
      **Verificar:** `uv run python main.py train` treina e cria `runs/gen_*.pt`, `runs/best.pt` e
      `runs/index.json`. (Para um teste rápido, reduzir `episodes`.)
- [ ] **Fase 2 — Janela e render por cor.** `render/window.py`, `render/glutils.py`,
      `render/renderer.py` (retângulos coloridos), `render/demo.py`.
      **Verificar:** `uv run python main.py demo --checkpoint runs/best.pt` abre a janela e mostra a
      IA jogando.
- [ ] **Fase 3 — Evolução.** **Verificar:** `uv run python main.py evolve` reproduz os checkpoints
      em sequência, do pior ao melhor.
- [ ] **Fase 4 — Texturas (opcional).** Carregar `bird.png`, `pipe.png`, `background.png` de
      `assets/` e trocar os retângulos por sprites.
- [ ] **Fase 5 — Polimento de CG (opcional).** HUD com geração/score; visualização da rede neural
      acendendo conforme decide; parallax/partículas.

---

## 7. Pontos de atenção (gotchas)
- **Matriz (causa comum de tela preta/torta):** `glUniformMatrix4fv(..., GL_TRUE, mvp)` com
  `mvp = proj @ model` e arrays `float32`. A origem do mundo é embaixo-esquerda (ortho com
  `bottom=0`, `top=height`).
- **Determinismo:** sempre criar a sim com `np.random.default_rng(cfg.seed)` no treino **e** na
  demo. Não usar `random`/`np.random` global para gerar os canos.
- **GPU vs tamanho do modelo:** a rede é minúscula; a 4070 não vai "trabalhar duro" no DQN básico —
  treinar até na CPU é rápido. O ganho real de GPU aparece se você vetorizar muitos ambientes em
  paralelo (ver extensões).
- **GLFW no Linux:** garantir drivers de GPU/OpenGL; pode ser preciso ter `libgl1` e libs de X11.
  Em servidor sem display, rodar **apenas** `train` (a demo precisa de janela).
- **Treino headless:** manter o import de OpenGL preguiçoso (dentro das funções de demo) para o
  `train` não exigir display.

## 8. Critérios de aceite
- `uv sync` instala o torch `cu128` e `torch.cuda.is_available()` é `True`.
- `uv run python main.py train` roda, loga o progresso e popula `runs/`.
- `uv run python main.py demo --checkpoint runs/best.pt` abre a janela e a IA joga.
- `uv run python main.py evolve` mostra a progressão entre gerações.
- O código de jogo (`simulation.py`) **não** importa OpenGL; o treino funciona sem display.

## 9. Extensões (opcional, ótimas para a nota de CG)
- **Visualizar a rede neural:** desenhar nós e conexões que mudam de cor/espessura conforme os
  pesos e a ativação durante o jogo — funde graficamente IA + OpenGL.
- **NEAT como segunda abordagem:** nova classe `NeatAgent(Agent)` (mesma interface) + um treino
  genético; o menu escolhe o algoritmo. Render e demo não mudam.
- **Ambientes vetorizados:** rodar N jogos em paralelo (batch de estados na GPU) para acelerar o
  treino e finalmente usar a 4070 de verdade.
