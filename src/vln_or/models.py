from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class ModelProfile:
    """A callable VLN/VLM service with a latency-accuracy-cost profile."""

    name: str
    accuracy: float
    latency: int
    call_cost: float
    energy_cost: float
    capacity_per_slot: int
    is_remote: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.accuracy <= 1.0:
            raise ValueError(f"Model accuracy must be in [0, 1], got {self.accuracy}")
        if self.latency < 0:
            raise ValueError("Model latency must be non-negative")
        if self.capacity_per_slot < 1:
            raise ValueError("Model capacity must be at least one")


@dataclass(frozen=True)
class Frontier:
    """A semantic frontier or waypoint in the partially explored building."""

    id: str
    label: str
    base_target_prob: float
    risk: float
    search_time: int = 1
    information_gain: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.base_target_prob <= 1.0:
            raise ValueError("Frontier target probability must be in [0, 1]")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("Frontier risk must be in [0, 1]")
        if self.search_time < 1:
            raise ValueError("Frontier search_time must be at least one slot")


@dataclass(frozen=True)
class Robot:
    """A quadruped robot participating in the search."""

    id: str
    battery: float = 100.0
    start: str = "base"
    risk_tolerance: float = 0.55


@dataclass(frozen=True)
class Scenario:
    """Static scenario data for one simulation episode."""

    horizon: int
    robots: tuple[Robot, ...]
    frontiers: tuple[Frontier, ...]
    models: Mapping[str, ModelProfile]
    travel_times: Mapping[tuple[str, str], int]
    target_frontier_id: str
    risk_threshold: float = 0.62
    high_value_probability: float = 0.55
    safe_fallback_energy: float = 0.05
    move_energy_per_slot: float = 0.6

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("Scenario horizon must be positive")
        frontier_ids = {f.id for f in self.frontiers}
        if self.target_frontier_id not in frontier_ids:
            raise ValueError("Target frontier must be one of the scenario frontiers")
        if "local" not in self.models:
            raise ValueError("Every scenario must define a 'local' model")

    @property
    def frontier_by_id(self) -> dict[str, Frontier]:
        return {frontier.id: frontier for frontier in self.frontiers}

    @property
    def robot_by_id(self) -> dict[str, Robot]:
        return {robot.id: robot for robot in self.robots}

    def travel_time(self, source: str, target: str) -> int:
        if source == target:
            return 0
        if (source, target) in self.travel_times:
            return self.travel_times[(source, target)]
        if (target, source) in self.travel_times:
            return self.travel_times[(target, source)]
        raise KeyError(f"Missing travel time between {source!r} and {target!r}")


@dataclass(frozen=True)
class PendingCall:
    """A delayed cloud model result."""

    ready_time: int
    robot_id: str
    frontier_id: str
    model_name: str


@dataclass(frozen=True)
class Action:
    """One robot decision for the current epoch."""

    robot_id: str
    frontier_id: str | None = None
    model_name: str = "local"
    wait_for_model: bool = False
    safe_fallback: bool = False

    @staticmethod
    def fallback(robot_id: str) -> "Action":
        return Action(robot_id=robot_id, frontier_id=None, safe_fallback=True)


@dataclass(frozen=True)
class Observation:
    """Policy-visible simulator state."""

    time: int
    horizon: int
    robot_positions: Mapping[str, str]
    robot_battery: Mapping[str, float]
    robot_busy_until: Mapping[str, int]
    robot_destinations: Mapping[str, str | None]
    frontier_probs: Mapping[str, float]
    visited_frontiers: frozenset[str]
    pending_calls: tuple[PendingCall, ...]
    detected: bool

    def idle_robots(self) -> list[str]:
        return [
            robot_id
            for robot_id, busy_until in self.robot_busy_until.items()
            if busy_until <= self.time and self.robot_battery[robot_id] > 0
        ]

    def remaining_frontiers(self) -> list[str]:
        return [
            frontier_id
            for frontier_id in self.frontier_probs
            if frontier_id not in self.visited_frontiers
        ]


@dataclass
class Metrics:
    """Aggregated episode metrics."""

    success: bool = False
    detection_time: int | None = None
    path_efficiency: float = 0.0
    travelled_slots: int = 0
    cloud_calls: int = 0
    local_calls: int = 0
    denied_actions: int = 0
    fallback_actions: int = 0
    collisions: int = 0
    cumulative_risk: float = 0.0
    energy_used: float = 0.0
    duplicated_searches: int = 0
    model_cost: float = 0.0
    rescue_objective: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "success": self.success,
            "detection_time": self.detection_time,
            "path_efficiency": round(self.path_efficiency, 4),
            "travelled_slots": self.travelled_slots,
            "cloud_calls": self.cloud_calls,
            "local_calls": self.local_calls,
            "denied_actions": self.denied_actions,
            "fallback_actions": self.fallback_actions,
            "collisions": self.collisions,
            "cumulative_risk": round(self.cumulative_risk, 4),
            "energy_used": round(self.energy_used, 4),
            "duplicated_searches": self.duplicated_searches,
            "model_cost": round(self.model_cost, 4),
            "rescue_objective": round(self.rescue_objective, 4),
            **self.extra,
        }
