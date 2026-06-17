"""Ponto de entrada e menu.

Uso por linha de comando:
    python main.py train --algo dqn
    python main.py train --algo ga
    python main.py train --algo neat
    python main.py demo  --checkpoint runs/dqn/best.pt
    python main.py evolve --algo neat

Sem argumentos: abre o menu interativo.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from flappy_ai.config import Config
from flappy_ai.checkpoints.manager import CheckpointManager

ALGOS = ("dqn", "ga", "neat")
W = 52  # largura interna da caixa


# ---------------------------------------------------------------------------
# Helpers de layout (ASCII puro -- compativel com qualquer terminal/encoding)
# ---------------------------------------------------------------------------

def _row(text="", align="left"):
    if align == "center":
        s = text.center(W - 2)
    else:
        s = text.ljust(W - 2)
    return f"  | {s} |"

def _top():  return "  +" + "=" * W + "+"
def _bot():  return "  +" + "=" * W + "+"
def _div():  return "  +" + "-" * W + "+"


def _clear():
    os.system("cls" if os.name == "nt" else "clear")


def _algo_info(cfg: Config) -> dict[str, dict]:
    """Para cada algoritmo, retorna best_score e numero de checkpoints."""
    info = {}
    for algo in ALGOS:
        d = _runs_dir(cfg, algo)
        if d.exists():
            items = CheckpointManager(d).list_checkpoints()
            gen_items = [e for e in items if e["file"].startswith("gen_")]
            if items:
                best = max(e["score"] for e in items)
                info[algo] = {"best": best, "gens": len(gen_items), "ok": True}
            else:
                info[algo] = {"best": None, "gens": 0, "ok": False}
        else:
            info[algo] = {"best": None, "gens": 0, "ok": False}
    return info


def _status_line(algo: str, data: dict) -> str:
    label = algo.upper().ljust(4)
    if data["ok"]:
        return f"{label}  best: {data['best']:>5} canos  ({data['gens']} gen)"
    return f"{label}  sem checkpoints ainda"


# ---------------------------------------------------------------------------
# Navegacao
# ---------------------------------------------------------------------------

def _runs_dir(cfg: Config, algo: str) -> Path:
    return cfg.runs_dir / algo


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


def _run_demo(cfg: Config, checkpoint) -> None:
    from flappy_ai.render.demo import run_demo
    run_demo(cfg, checkpoint)


def _run_evolution(cfg: Config) -> None:
    from flappy_ai.render.demo import run_evolution
    run_evolution(cfg)


# ---------------------------------------------------------------------------
# Sub-menu de cada algoritmo
# ---------------------------------------------------------------------------

def _algo_menu(cfg: Config, algo: str) -> None:
    label = algo.upper()
    while True:
        _clear()
        info = _algo_info(cfg)
        d = info[algo]

        print(_top())
        print(_row(f"FLAPPY AI  >>  {label}", "center"))
        print(_div())
        if d["ok"]:
            print(_row(f"Melhor score: {d['best']} canos  |  {d['gens']} checkpoints"))
        else:
            print(_row("Nenhum checkpoint encontrado."))
        print(_div())
        print(_row())
        print(_row("[1]  Assistir ao melhor checkpoint"))
        print(_row("[2]  Ver evolucao (checkpoints em sequencia)"))
        print(_row("[3]  Treinar"))
        print(_row())
        print(_row("[0]  Voltar"))
        print(_row())
        print(_bot())

        choice = input("\n  > ").strip()

        if choice == "1":
            if not d["ok"]:
                input("\n  Sem checkpoints. Pressione Enter para voltar.")
                continue
            cfg2 = Config()
            cfg2.runs_dir = _runs_dir(cfg2, algo)
            best_tag = "best_neat" if algo == "neat" else f"best_{algo}" if algo == "ga" else "best"
            best_path = cfg2.runs_dir / f"{best_tag}.pt"
            if not best_path.exists():
                # Fallback: pega o ultimo do index.
                items = CheckpointManager(cfg2.runs_dir).list_checkpoints()
                best_path = cfg2.runs_dir / items[-1]["file"]
            _run_demo(cfg2, best_path)

        elif choice == "2":
            if not d["ok"]:
                input("\n  Sem checkpoints. Pressione Enter para voltar.")
                continue
            cfg2 = Config()
            cfg2.runs_dir = _runs_dir(cfg2, algo)
            _run_evolution(cfg2)

        elif choice == "3":
            cfg2 = Config()
            _run_train(cfg2, algo)

        elif choice == "0":
            return


# ---------------------------------------------------------------------------
# Menu principal
# ---------------------------------------------------------------------------

def interactive_menu(cfg: Config) -> None:
    while True:
        _clear()
        info = _algo_info(cfg)

        print(_top())
        print(_row("FLAPPY AI", "center"))
        print(_row("Selecione o algoritmo", "center"))
        print(_div())
        print(_row())
        print(_row(f"  [1]  {_status_line('dqn',  info['dqn'])}"))
        print(_row(f"  [2]  {_status_line('ga',   info['ga'])}"))
        print(_row(f"  [3]  {_status_line('neat', info['neat'])}"))
        print(_row())
        print(_row("  [0]  Sair"))
        print(_row())
        print(_bot())

        choice = input("\n  > ").strip()

        if choice == "1":
            _algo_menu(cfg, "dqn")
        elif choice == "2":
            _algo_menu(cfg, "ga")
        elif choice == "3":
            _algo_menu(cfg, "neat")
        elif choice == "0":
            _clear()
            return


# ---------------------------------------------------------------------------
# CLI direto (sem menu)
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
    cfg = Config()

    if args.command == "train":
        _run_train(cfg, args.algo)
    elif args.command == "demo":
        _run_demo(cfg, args.checkpoint)
    elif args.command == "evolve":
        cfg.runs_dir = _runs_dir(cfg, args.algo)
        _run_evolution(cfg)
    else:
        interactive_menu(cfg)


if __name__ == "__main__":
    main()
