"""Backlot simulate run: generate a demo production run for the board (OpenMontage)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimulatedStage:
    name: str
    status: str = "completed"
    cost_usd: float = 0.0
    duration_s: float = 1.0


@dataclass
class SimulatedRun:
    project: str
    stages: list[SimulatedStage] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_duration_s: float = 0.0

    def add(self, name: str, cost: float = 0.0, duration: float = 1.0) -> None:
        self.stages.append(SimulatedStage(name=name, cost_usd=cost, duration_s=duration))
        self.total_cost_usd += cost
        self.total_duration_s += duration


def simulate_run(project: str, stage_names: list[str]) -> SimulatedRun:
    run = SimulatedRun(project=project)
    for i, name in enumerate(stage_names):
        run.add(name, cost=round(0.05 * (i + 1), 3), duration=round(1.0 + 0.2 * i, 2))
    return run
