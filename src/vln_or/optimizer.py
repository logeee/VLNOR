from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable

from .models import Action, Observation, Scenario


@dataclass(frozen=True)
class Column:
    """One short-horizon plan for one robot."""

    robot_id: str
    frontiers: tuple[str, ...]
    models: tuple[str, ...]
    first_action: Action
    value: float
    duration: int
    risk: float
    model_cost: float
    cloud_calls: int


class ColumnGenerator:
    """Generate time-expanded route/model columns for receding-horizon planning."""

    def __init__(
        self,
        depth: int = 2,
        candidate_limit: int = 5,
        risk_weight: float = 4.0,
        model_cost_weight: float = 0.4,
        time_weight: float = 0.25,
    ):
        self.depth = depth
        self.candidate_limit = candidate_limit
        self.risk_weight = risk_weight
        self.model_cost_weight = model_cost_weight
        self.time_weight = time_weight

    def generate(self, observation: Observation, scenario: Scenario) -> dict[str, list[Column]]:
        columns_by_robot: dict[str, list[Column]] = {}
        candidates = self._candidate_frontiers(observation, scenario)
        model_names = tuple(scenario.models)

        for robot_id in observation.idle_robots():
            columns: list[Column] = [self._fallback_column(robot_id)]
            position = observation.robot_positions[robot_id]
            max_depth = min(self.depth, len(candidates))
            for depth in range(1, max_depth + 1):
                for route in itertools.permutations(candidates, depth):
                    for models in itertools.product(model_names, repeat=depth):
                        column = self._build_column(
                            robot_id,
                            position,
                            route,
                            models,
                            observation,
                            scenario,
                        )
                        columns.append(column)
            columns.sort(key=lambda item: item.value, reverse=True)
            columns_by_robot[robot_id] = columns[: max(1, self.candidate_limit * 4)]
        return columns_by_robot

    def select_greedy(
        self, columns_by_robot: dict[str, list[Column]], scenario: Scenario
    ) -> dict[str, Column]:
        """Greedy master selection with duplicate-frontier and cloud-capacity penalties."""

        selected: dict[str, Column] = {}
        occupied_frontiers: set[str] = set()
        remote_calls = {name: 0 for name, model in scenario.models.items() if model.is_remote}

        for robot_id, columns in sorted(columns_by_robot.items()):
            best_column = columns[0]
            best_score = float("-inf")
            for column in columns:
                score = column.value
                duplicate_count = len(set(column.frontiers) & occupied_frontiers)
                score -= 4.0 * duplicate_count
                for model_name in column.models:
                    model = scenario.models[model_name]
                    if model.is_remote:
                        over = max(
                            0,
                            remote_calls[model_name] + 1 - model.capacity_per_slot,
                        )
                        score -= 5.0 * over
                if score > best_score:
                    best_score = score
                    best_column = column

            selected[robot_id] = best_column
            occupied_frontiers.update(best_column.frontiers)
            for model_name in best_column.models:
                model = scenario.models[model_name]
                if model.is_remote:
                    remote_calls[model_name] += 1

        return selected

    def _candidate_frontiers(
        self, observation: Observation, scenario: Scenario
    ) -> tuple[str, ...]:
        remaining = observation.remaining_frontiers()
        remaining.sort(
            key=lambda frontier_id: (
                observation.frontier_probs[frontier_id]
                + scenario.frontier_by_id[frontier_id].information_gain
                - 0.4 * scenario.frontier_by_id[frontier_id].risk
            ),
            reverse=True,
        )
        return tuple(remaining[: self.candidate_limit])

    def _build_column(
        self,
        robot_id: str,
        position: str,
        route: tuple[str, ...],
        models: tuple[str, ...],
        observation: Observation,
        scenario: Scenario,
    ) -> Column:
        duration = 0
        risk = 0.0
        model_cost = 0.0
        reward = 0.0
        current_position = position
        cloud_calls = 0

        for order, (frontier_id, model_name) in enumerate(zip(route, models)):
            frontier = scenario.frontier_by_id[frontier_id]
            model = scenario.models[model_name]
            leg = scenario.travel_time(current_position, frontier_id) + frontier.search_time
            duration += max(1, leg)
            risk += frontier.risk
            model_cost += model.call_cost
            cloud_calls += int(model_name == "cloud")
            probability = observation.frontier_probs[frontier_id]
            delayed_discount = 1.0 / (1.0 + 0.3 * model.latency)
            time_discount = 1.0 / (1.0 + self.time_weight * duration)
            novelty = frontier.information_gain * (0.5 if order else 1.0)
            reward += (
                100.0
                * probability
                * model.accuracy
                * delayed_discount
                * time_discount
                + 8.0 * novelty
            )
            current_position = frontier_id

        value = reward - self.risk_weight * risk - self.model_cost_weight * model_cost
        first_model = models[0]
        first_action = Action(
            robot_id=robot_id,
            frontier_id=route[0],
            model_name=first_model,
            wait_for_model=scenario.models[first_model].latency > 1
            and observation.frontier_probs[route[0]] < 0.25,
        )
        return Column(
            robot_id=robot_id,
            frontiers=route,
            models=models,
            first_action=first_action,
            value=value,
            duration=duration,
            risk=risk,
            model_cost=model_cost,
            cloud_calls=cloud_calls,
        )

    def _fallback_column(self, robot_id: str) -> Column:
        return Column(
            robot_id=robot_id,
            frontiers=(),
            models=(),
            first_action=Action.fallback(robot_id),
            value=-0.2,
            duration=1,
            risk=0.0,
            model_cost=0.0,
            cloud_calls=0,
        )


class ColumnOracle:
    """Small-scale exact master selection over generated columns."""

    def __init__(self, generator: ColumnGenerator | None = None):
        self.generator = generator or ColumnGenerator(depth=2, candidate_limit=4)

    def solve(self, observation: Observation, scenario: Scenario) -> dict[str, Column]:
        columns_by_robot = self.generator.generate(observation, scenario)
        robot_ids = tuple(columns_by_robot)
        if not robot_ids:
            return {}

        best_value = float("-inf")
        best_selection: tuple[Column, ...] | None = None
        for selection in itertools.product(*(columns_by_robot[rid] for rid in robot_ids)):
            if not self._is_capacity_feasible(selection, scenario):
                continue
            value = self._master_value(selection)
            if value > best_value:
                best_value = value
                best_selection = selection

        if best_selection is None:
            return {}
        return {column.robot_id: column for column in best_selection}

    def _is_capacity_feasible(
        self, selection: Iterable[Column], scenario: Scenario
    ) -> bool:
        usage = {name: 0 for name, model in scenario.models.items() if model.is_remote}
        for column in selection:
            for model_name in column.models:
                model = scenario.models[model_name]
                if model.is_remote:
                    usage[model_name] += 1
                    if usage[model_name] > model.capacity_per_slot:
                        return False
        return True

    def _master_value(self, selection: Iterable[Column]) -> float:
        value = 0.0
        seen_frontiers: set[str] = set()
        for column in selection:
            value += column.value
            duplicates = len(set(column.frontiers) & seen_frontiers)
            value -= 8.0 * duplicates
            seen_frontiers.update(column.frontiers)
        return value
