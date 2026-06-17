"""Salvar e carregar checkpoints + manter um index.json navegavel.

Cada checkpoint e minusculo (a rede e pequena), entao salvamos com frequencia.
O index permite ao menu listar as geracoes e suas pontuacoes sem precisar abrir
cada arquivo .pt.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ..agent.base import Agent


class CheckpointManager:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.runs_dir / "index.json"
        self.index: list[dict] = self._load_index()

    def _load_index(self) -> list[dict]:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text())
        return []

    def _write_index(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2))

    def save(self, agent: Agent, episode: int, score: float,
             extra: dict | None = None, tag: str | None = None) -> Path:
        name = tag or f"gen_{episode:04d}"
        path = self.runs_dir / f"{name}.pt"
        payload = {
            "agent": agent.state_dict(),
            "episode": episode,
            "score": score,
            "extra": extra or {},
        }
        torch.save(payload, path)
        # Atualiza o index sem duplicar a mesma entrada (ex.: 'best').
        self.index = [e for e in self.index if e["file"] != path.name]
        self.index.append({"file": path.name, "episode": episode, "score": score})
        self.index.sort(key=lambda e: e["episode"])
        self._write_index()
        return path

    def load(self, path: str | Path) -> dict:
        # map_location='cpu' funciona mesmo se voce treinou na GPU e quer so assistir.
        return torch.load(Path(path), map_location="cpu")

    def list_checkpoints(self) -> list[dict]:
        """Lista ordenada por episodio -- pronta para o menu."""
        return list(self.index)

    def evolution_sequence(self) -> list[Path]:
        """Caminhos dos checkpoints 'gen_*' em ordem cronologica (para a evolucao)."""
        return [self.runs_dir / e["file"] for e in self.index
                if e["file"].startswith("gen_")]
