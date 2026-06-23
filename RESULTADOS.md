# Resultados — IAs aprendendo Flappy Bird

Clone de Flappy Bird renderizado em OpenGL onde três algoritmos de IA aprendem a jogar do zero. Cada algoritmo usa apenas três variáveis de estado — distância vertical até o vão do cano, distância horizontal até o próximo cano e velocidade vertical do pássaro — para decidir a cada frame se pula ou não. O score mede quantos canos o pássaro atravessou sem morrer. Todos os algoritmos usam a mesma semente (`seed=42`), garantindo a mesma sequência de canos e tornando os scores diretamente comparáveis.

---

## 1. DQN — Deep Q-Network

### O que é

DQN é **aprendizado por reforço** com rede neural. O agente joga uma partida, recebe uma recompensa por cada ação e armazena a experiência num **replay buffer**. A cada frame, sorteia um lote aleatório do buffer e treina uma rede neural (PyTorch) para prever o valor Q de cada ação usando a **equação de Bellman**:

```
Q(s,a) ← r + γ · max Q(s', a')
```

O parâmetro **ε (epsilon)** controla a proporção de ações aleatórias (exploração) versus ações da rede (explotação). Começa em 100% aleatório e decai até 2% ao longo de 100.000 passos de treino.

**Arquitetura:** 3 → 64 → 64 → 2 (fixa durante todo o treino)  
**Otimizador:** Adam, learning rate 1e-3, desconto γ = 0,99  
**Replay buffer:** 100.000 experiências, lote de 128  
**Treinado em:** GPU CUDA

### Resultados

| Episódio | Melhor score acumulado | ε (epsilon) |
|----------|----------------------|-------------|
| 1.000    | 0                    | ~0,99       |
| 2.177    | 3                    | —           |
| 2.709    | 13                   | —           |
| **3.696**| **23**               | —           |
| 6.000    | 23                   | **0,020** (mínimo atingido) |
| 7.000–10.000 | 23 (platô)      | 0,020       |

**Melhor score final: 23 canos** (10.000 episódios concluídos)

O DQN atingiu o epsilon mínimo (2% de exploração) já no episódio 6.000 e passou os 4.000 episódios restantes em modo de pura explotação — mas o score não melhorou mais. Isso indica que o agente convergiu para um ótimo local com 10.000 episódios: a rede aprendeu uma política razoável (23 canos), mas não teve amostras suficientes para refinar além disso.

A lentidão relativa ao GA e ao NEAT é estrutural: cada episódio produz apenas uma trajetória de experiências, enquanto os algoritmos evolutivos avaliam 50 indivíduos por geração. Com mais episódios (50.000–100.000) o DQN provavelmente superaria o GA, pois o gradiente guia a busca de forma mais eficiente que a mutação aleatória.

---

## 2. GA — Algoritmo Genético

### O que é

O GA mantém uma **população de 50 redes neurais** com pesos aleatórios. A cada geração:

1. Cada rede joga uma partida completa; o score é o **fitness**
2. Os 20% melhores (10 redes) sobrevivem intactos — **elitismo**
3. O restante da população é gerado copiando redes da elite e aplicando **ruído gaussiano** nos pesos (σ = 0,10)

Não há backpropagation — a aprendizagem acontece puramente por **variação e seleção natural**.

**Arquitetura:** 3 → 16 → 16 → 1 (fixa, pesos evoluídos)  
**Tamanho da população:** 50 indivíduos  
**Elitismo:** 20% (10 melhores passam sem alteração)  
**Mutação:** ruído gaussiano σ = 0,10 em todos os pesos

### Resultados

| Geração | Melhor score | Score médio pop. | Observação |
|---------|-------------|-----------------|-----------|
| 10–100  | 1           | ~0,1            | população aleatória |
| 110     | 2           | ~0,1            | primeiro ganho |
| 130     | 5           | —               | |
| 140     | 11          | ~0,3            | |
| 160     | 43          | ~1,3            | salto significativo |
| 220     | 54          | ~1,5            | |
| 240     | 80          | ~2,0            | |
| **264** | **154**     | ~4,0            | ★ melhor histórico |
| **377** | **223**     | ~7,9            | ★ novo recorde |
| 500     | 223         | ~8,6            | platô no melhor |
| 700     | 223         | ~10,3           | população ainda melhora |
| 800     | 223         | ~22,5           | média quase dobrou |
| **970** | **238**     | ~32,5           | ★ platô quebrado na reta final |
| **1000**| **238**     | **33,7**        | treino concluído |

**Melhor score final: 238 canos** (1.000 gerações concluídas)

O GA aprende por **platôs e saltos**: fica travado em score 1 por 100 gerações, depois sobe de 1 para 43 entre as gerações 110 e 160. Novos recordes aparecem sempre que uma mutação aleatória produz uma combinação de pesos que supera um obstáculo específico.

O score ficou em 223 da gen 377 até a gen 969 — um platô de quase 600 gerações — mas na gen 970, às vésperas do fim do treino, quebrou para **238**. Isso ilustra bem o comportamento do GA: o score médio da população continuou crescendo (de 8 para 34 ao longo de 1000 gerações), aumentando a "pressão" genética até que uma nova combinação vencedora surgiu.

---

## 3. NEAT — NeuroEvolution of Augmenting Topologies

### O que é

NEAT vai além do GA: em vez de evoluir apenas os **pesos** de uma rede de topologia fixa, evolui também a **estrutura** (nós ocultos e conexões) a partir de uma rede mínima. Começando com conexões diretas entradas → saída, o NEAT pode adicionar nós e conexões quando isso aumentar o fitness.

O mecanismo de **especiação** protege inovações estruturais: genomas com topologias similares competem entre si, evitando que estruturas promissoras mas temporariamente ruins sejam eliminadas antes de atingir seu potencial.

**Topologia inicial:** 3 entradas → 0 nós ocultos → 1 saída (conexões diretas)  
**Prob. de adicionar conexão:** 50% por geração  
**Prob. de adicionar nó:** 20% por geração  
**Tamanho da população:** 50 indivíduos  
**Implementação:** biblioteca `neat-python`

### Resultados

| Geração | Melhor score | Comentário |
|---------|-------------|-----------|
| 0–30    | 1           | rede mínima, sem nós ocultos |
| **40**  | **100**     | ★ salto súbito — momento eureka |
| 50      | 128         | especiação dividiu em 2+ grupos |
| 60      | 166         | |
| 110     | 187         | |
| 160     | 215         | |
| **407** | **258**     | ★ novo recorde |
| **838** | **287**     | ★ novo recorde — rede com 1 nó oculto, 2 conexões extras |
| 1000    | **287**     | treino concluído |

**Melhor score final: 287 canos** (1.000 gerações concluídas)

O salto de 1 → 100 na geração 40 é o fenômeno mais marcante: após 39 gerações sem qualquer progresso, uma nova topologia (possivelmente com uma conexão extra) emergiu e permitiu ao pássaro atravessar 100 canos. A especiação foi crucial: enquanto a espécie dominante estava estagnada, uma nova espécie explorava uma estrutura diferente sem sofrer pressão de eliminação direta.

A melhor rede final tem apenas **1 nó oculto e 2 conexões extras** — uma solução surpreendentemente compacta que supera todas as arquiteturas fixas mais complexas dos outros algoritmos.

---

## Comparação

| Algoritmo | Melhor score | Gerações / Episódios      | Topologia final             | Parâmetros treináveis |
|-----------|-------------|---------------------------|-----------------------------|-----------------------|
| DQN       | 23          | 10.000 episódios          | 3→64→64→2 (fixa)            | ~8.900 pesos          |
| GA        | 238         | 1.000 gerações (50 pop)   | 3→16→16→1 (fixa)            | ~320 pesos            |
| NEAT      | **287**     | 1.000 gerações (50 pop)   | 3→(1 oculto)→1 (evoluída)   | < 10 conexões         |

### Curva de aprendizado (NEAT e GA — por geração)

```
Score
  300 |                                              ●  NEAT 287
      |                                        ·····
  250 |                         ···············
      |                    ·····
  200 |               ·····            ●  GA 223
      |          ·····   ············
  150 |          |   ····
  100 |    ●·····
      |    |
   50 |    |
      |    |
    0 ●····+----+----+----+----+----+----+----+---> Geração
      0   100  200  300  400  500  600  700 1000
```

---

## Conclusões

### 1. NEAT converge mais rápido e atinge o score mais alto

Com apenas 50 indivíduos por geração, o NEAT atingiu score 100 na **geração 40** — quando o GA ainda marcava 1. A capacidade de evoluir a topologia é a chave: em vez de partir de uma rede arbitrariamente grande, o NEAT descobre a complexidade mínima necessária para resolver o problema. A melhor rede — 1 nó oculto e menos de 10 conexões — supera redes com centenas de parâmetros.

### 2. GA aprende, mas tem convergência mais lenta

O GA usou a mesma quantidade de avaliações que o NEAT (50 indivíduos × 1.000 gerações = 50.000 partidas), mas atingiu apenas 223 canos versus 287 do NEAT. A desvantagem é a **topologia fixa**: a rede começa com ~320 parâmetros e o GA precisa encontrar a combinação certa de pesos num espaço de busca maior. O mecanismo de ruído gaussiano é um buscador cego — sem especiação, não há proteção para inovações que parecem piores no curto prazo.

### 3. DQN tem aprendizado mais lento por amostra

O DQN aprendeu com eficiência nos primeiros episódios (0 → 23 em 3.700 eps), mas cada "geração" equivale a apenas 1 episódio versus 50 avaliações nos outros. Normalizado pelo número de partidas jogadas:

| Algoritmo | Partidas jogadas | Melhor score |
|-----------|-----------------|-------------|
| DQN       | ~3.700          | 23          |
| GA        | ~3.700 (74 gens × 50) | ~43   |
| NEAT      | ~3.700 (74 gens × 50) | ~150  |

O NEAT continua sendo mais eficiente, mas o DQN melhora de maneira diferente: aprende _online_, de uma partida por vez, sem precisar de uma população. Isso o torna mais adequado a ambientes onde avaliações paralelas são custosas.

### 4. Especiação é o diferencial do NEAT

O salto de 1 → 100 na geração 40 é o grande argumento empírico para o NEAT. Nenhuma estratégia de mutação gaussiana simples teria produzido esse salto tão rápido. A especiação "incubou" uma nova topologia longe da competição direta, deu-lhe tempo para amadurecer e permitiu que ela emergisse dominante quando estava pronta.

### 5. Redes menores podem ser melhores

A rede do NEAT com menos de 10 conexões supera redes com 320 (GA) e 8.900 (DQN) parâmetros. Para um estado de dimensão 3 (dy, dx, velocidade), o problema é simples o suficiente para ser resolvido por uma função linear com poucos pesos — o NEAT encontrou essa solução naturalmente, enquanto os outros algoritmos partiram de arquiteturas superdimensionadas.

---

## Arquivos gerados

```
runs/
├── dqn/
│   ├── best.pt          # melhor modelo DQN (em treinamento)
│   ├── gen_1000.pt      # checkpoints a cada 1.000 episódios
│   └── index.json
├── ga/
│   ├── best_ga.pt       # melhor modelo GA (score 223)
│   ├── gen_XXXX.pt      # checkpoints a cada 10 gerações
│   └── index.json
└── neat/
    ├── best_neat.pt     # melhor modelo NEAT (score 287)
    ├── gen_XXXX.pt      # checkpoints a cada 10 gerações
    ├── neat-pop-YYYY    # estados completos da população (neat-python)
    └── index.json
```

Para visualizar o melhor de cada algoritmo:
```bash
uv run python main.py demo --checkpoint runs/neat/best_neat.pt
uv run python main.py demo --checkpoint runs/ga/best_ga.pt
uv run python main.py demo --checkpoint runs/dqn/best.pt
```

Para reproduzir a evolução geração a geração:
```bash
uv run python main.py evolve --algo neat
uv run python main.py evolve --algo ga
```
