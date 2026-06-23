"""Ponto de entrada.

Sem argumentos:  abre o menu grafico (OpenGL).
Com argumentos:  atalho direto pela linha de comando.

    python main.py train  --algo dqn
    python main.py demo   --checkpoint runs/dqn/best.pt
    python main.py evolve --algo neat
"""
from __future__ import annotations

import argparse
from pathlib import Path

from flappy_ai.config import Config, ROOT
from flappy_ai.checkpoints.manager import CheckpointManager

ALGOS = ("dqn", "ga", "neat")


# ---------------------------------------------------------------------------
# Acoes diretas
# ---------------------------------------------------------------------------

def _runs_dir(cfg: Config, algo: str) -> Path:
    return ROOT / "runs" / algo


def _best_checkpoint(algo: str) -> Path | None:
    d = ROOT / "runs" / algo
    tag = {"neat": "best_neat", "ga": "best_ga"}.get(algo, "best")
    p = d / f"{tag}.pt"
    if p.exists():
        return p
    items = CheckpointManager(d).list_checkpoints() if d.exists() else []
    return (d / items[-1]["file"]) if items else None


def _run_train(cfg: Config, algo: str) -> None:
    cfg.runs_dir = _runs_dir(cfg, algo)
    if algo == "dqn":
        from flappy_ai.training.trainer import train
        train(cfg)
    elif algo == "ga":
        from flappy_ai.training.trainer_ga import train_ga
        train_ga(cfg)
    else:
        from flappy_ai.training.trainer_neat import train_neat
        train_neat(cfg)


def _run_demo(cfg: Config, checkpoint: str | Path) -> None:
    from flappy_ai.render.demo import run_demo
    run_demo(cfg, checkpoint)


def _run_evolution(cfg: Config, algo: str) -> None:
    cfg2 = Config()
    cfg2.runs_dir = _runs_dir(cfg2, algo)
    from flappy_ai.render.demo import run_evolution
    run_evolution(cfg2)


# ---------------------------------------------------------------------------
# Menu grafico (modo padrao sem argumentos)
# ---------------------------------------------------------------------------

def _interactive_menu(cfg: Config) -> None:
    """Loop do menu OpenGL: abre o menu, executa a acao, repete."""
    from flappy_ai.render.menu import run_menu

    while True:
        result = run_menu(cfg)
        if result is None:
            break                              # janela fechada pelo usuario

        algo, action = result

        if action == "watch":
            best = _best_checkpoint(algo)
            if best is None:
                print(f"[{algo.upper()}] Sem checkpoints. Treine primeiro.")
                continue
            cfg2 = Config()
            cfg2.runs_dir = _runs_dir(cfg2, algo)
            _run_demo(cfg2, best)

        elif action == "evolve":
            _run_evolution(cfg, algo)

        elif action == "train":
            cfg2 = Config()
            _run_train(cfg2, algo)


# ---------------------------------------------------------------------------
# CLI direto
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Flappy Bird + IA")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="treina sem renderizar")
    p_train.add_argument("--algo", choices=ALGOS, default="dqn")

    p_demo = sub.add_parser("demo", help="assiste a um checkpoint")
    p_demo.add_argument("--checkpoint", required=True)

    p_evolve = sub.add_parser("evolve", help="reproduz a evolucao")
    p_evolve.add_argument("--algo", choices=ALGOS, default="dqn")

    args = parser.parse_args()
    cfg  = Config()

    if args.command == "train":
        _run_train(cfg, args.algo)
    elif args.command == "demo":
        _run_demo(cfg, args.checkpoint)
    elif args.command == "evolve":
        _run_evolution(cfg, args.algo)
    else:
        _interactive_menu(cfg)


if __name__ == "__main__":
    main()
