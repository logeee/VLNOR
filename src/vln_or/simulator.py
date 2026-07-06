from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Mapping

from .models import Action, Metrics, Observation, PendingCall, Scenario


@dataclass
class _RobotRuntime:
    position: str
    battery: float
    busy_until: int = 0
    destination: str | None = None
    active_model: str = "local"


class EmergencyVLNSimulator:
    """Discrete-time simulator for emergency cloud-device VLN scheduling."""

    def __init__(self, scenario: Scenario, seed: int = 0):
        self.scenario = scenario
        self.rng = random.Random(seed)
        self.time = 0
        self.robots = {
            robot.id: _RobotRuntime(position=robot.start, battery=robot.battery)
            for robot in scenario.robots
        }
        self.frontier_probs = {
            frontier.id: frontier.base_target_prob for frontier in scenario.frontiers
        }
        self.visited_frontiers: set[str] = set()
        self.pending_calls: list[PendingCall] = []
        self.detected = False
        self.metrics = Metrics()
        self._last_search_by_frontier: dict[str, str] = {}
        self._model_usage_by_slot: dict[tuple[int, str], int] = {}

    def observation(self) -> Observation:
        return Observation(
            time=self.time,
            horizon=self.scenario.horizon,
            robot_positions={rid: state.position for rid, state in self.robots.items()},
            robot_battery={rid: state.battery for rid, state in self.robots.items()},
            robot_busy_until={
                rid: state.busy_until for rid, state in self.robots.items()
            },
            robot_destinations={
                rid: state.destination for rid, state in self.robots.items()
            },
            frontier_probs=dict(self.frontier_probs),
            visited_frontiers=frozenset(self.visited_frontiers),
            pending_calls=tuple(self.pending_calls),
            detected=self.detected,
        )

    def run(self, policy: object) -> Metrics:
        """Run one episode with a policy exposing decide(observation, scenario)."""

        while not self.done:
            observation = self.observation()
            actions = policy.decide(observation, self.scenario)
            self.step(actions)
        self._finalize_metrics()
        return self.metrics

    @property
    def done(self) -> bool:
        return self.detected or self.time >= self.scenario.horizon

    def step(self, actions: Iterable[Action] | Mapping[str, Action]) -> None:
        if self.done:
            return
        self._complete_arrivals()
        self._resolve_pending_calls()

        action_map = self._normalize_actions(actions)
        self._model_usage_by_slot.clear()
        for robot_id in self.observation().idle_robots():
            action = action_map.get(robot_id)
            if action is None:
                continue
            self._apply_action(action)

        self.time += 1

    def _normalize_actions(
        self, actions: Iterable[Action] | Mapping[str, Action]
    ) -> dict[str, Action]:
        if isinstance(actions, Mapping):
            return dict(actions)
        return {action.robot_id: action for action in actions}

    def _apply_action(self, action: Action) -> None:
        robot = self.robots[action.robot_id]
        if robot.battery <= 0 or robot.busy_until > self.time:
            return

        if action.safe_fallback or action.frontier_id is None:
            self.metrics.fallback_actions += 1
            self._consume_energy(action.robot_id, self.scenario.safe_fallback_energy)
            return

        frontier = self.scenario.frontier_by_id[action.frontier_id]
        model = self.scenario.models.get(action.model_name, self.scenario.models["local"])
        if not self._reserve_model_capacity(model.name):
            self.metrics.denied_actions += 1
            model = self.scenario.models["local"]

        self._record_model_call(model.name)
        self.metrics.model_cost += model.call_cost
        self._consume_energy(action.robot_id, model.energy_cost)

        if model.latency == 0:
            self._apply_model_result(action.frontier_id, model.name)
        else:
            self.pending_calls.append(
                PendingCall(
                    ready_time=self.time + model.latency,
                    robot_id=action.robot_id,
                    frontier_id=action.frontier_id,
                    model_name=model.name,
                )
            )
            if action.wait_for_model:
                robot.busy_until = self.time + model.latency
                robot.destination = None
                return

        if self._should_deny_for_safety(action.frontier_id):
            self.metrics.denied_actions += 1
            self._consume_energy(action.robot_id, self.scenario.safe_fallback_energy)
            return

        travel = self.scenario.travel_time(robot.position, action.frontier_id)
        duration = max(1, travel + frontier.search_time)
        robot.busy_until = self.time + duration
        robot.destination = action.frontier_id
        robot.active_model = model.name
        self.metrics.travelled_slots += duration
        self.metrics.cumulative_risk += frontier.risk
        self._consume_energy(
            action.robot_id, duration * self.scenario.move_energy_per_slot
        )

        collision_prob = 0.08 * frontier.risk
        if self.rng.random() < collision_prob:
            self.metrics.collisions += 1
            self.metrics.cumulative_risk += 1.0

    def _reserve_model_capacity(self, model_name: str) -> bool:
        model = self.scenario.models[model_name]
        key = (self.time, model_name)
        used = self._model_usage_by_slot.get(key, 0)
        if used >= model.capacity_per_slot:
            return False
        self._model_usage_by_slot[key] = used + 1
        return True

    def _record_model_call(self, model_name: str) -> None:
        if model_name == "cloud":
            self.metrics.cloud_calls += 1
        else:
            self.metrics.local_calls += 1

    def _consume_energy(self, robot_id: str, amount: float) -> None:
        robot = self.robots[robot_id]
        consumed = min(robot.battery, amount)
        robot.battery -= consumed
        self.metrics.energy_used += consumed

    def _should_deny_for_safety(self, frontier_id: str) -> bool:
        frontier = self.scenario.frontier_by_id[frontier_id]
        probability = self.frontier_probs[frontier_id]
        if frontier.risk <= self.scenario.risk_threshold:
            return False
        return probability < self.scenario.high_value_probability

    def _resolve_pending_calls(self) -> None:
        ready = [call for call in self.pending_calls if call.ready_time <= self.time]
        self.pending_calls = [
            call for call in self.pending_calls if call.ready_time > self.time
        ]
        for call in ready:
            self._apply_model_result(call.frontier_id, call.model_name)

    def _apply_model_result(self, frontier_id: str, model_name: str) -> None:
        model = self.scenario.models[model_name]
        current = self.frontier_probs[frontier_id]
        if frontier_id == self.scenario.target_frontier_id:
            updated = current + model.accuracy * (1.0 - current)
        else:
            updated = current * (1.0 - 0.75 * model.accuracy)
        self.frontier_probs[frontier_id] = max(0.005, min(0.995, updated))

    def _complete_arrivals(self) -> None:
        for robot_id, robot in self.robots.items():
            if robot.destination is None or robot.busy_until > self.time:
                continue

            frontier_id = robot.destination
            robot.position = frontier_id
            robot.destination = None
            if frontier_id in self._last_search_by_frontier:
                self.metrics.duplicated_searches += 1
            self._last_search_by_frontier[frontier_id] = robot_id
            self.visited_frontiers.add(frontier_id)

            if frontier_id == self.scenario.target_frontier_id:
                model = self.scenario.models[robot.active_model]
                detection_chance = min(
                    0.98, 0.2 + 0.75 * model.accuracy + 0.25 * self.frontier_probs[frontier_id]
                )
                if self.rng.random() < detection_chance:
                    self.detected = True
                    self.metrics.success = True
                    self.metrics.detection_time = self.time
                    return
            else:
                self.frontier_probs[frontier_id] = min(
                    self.frontier_probs[frontier_id],
                    0.02,
                )

    def _finalize_metrics(self) -> None:
        if self.metrics.detection_time is None and self.detected:
            self.metrics.detection_time = self.time
        if self.metrics.success and self.metrics.travelled_slots:
            self.metrics.path_efficiency = 1.0 / max(1, self.metrics.travelled_slots)
        time_penalty = (
            self.metrics.detection_time
            if self.metrics.detection_time is not None
            else self.scenario.horizon + 10
        )
        self.metrics.rescue_objective = (
            time_penalty
            + 8.0 * self.metrics.collisions
            + 2.5 * self.metrics.cumulative_risk
            + 1.2 * self.metrics.duplicated_searches
            + 0.4 * self.metrics.model_cost
            + 0.03 * self.metrics.energy_used
        )
