from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass, field
from statistics import mean
from typing import Iterable, Mapping

from .models import Metrics, Robot


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class GraphNode:
    id: str
    kind: str
    target_relevance: float
    hazard: float
    search_time: int = 1


@dataclass(frozen=True)
class GraphScenario:
    horizon: int
    robots: tuple[Robot, ...]
    nodes: Mapping[str, GraphNode]
    edges: Mapping[str, tuple[str, ...]]
    target_node: str
    start_node: str = "base"
    cloud_latency: int = 3
    cloud_capacity: int = 1
    cloud_cost: float = 0.9
    cloud_accuracy: float = 0.9
    device_noise: float = 0.24
    hazard_growth: float = 0.012
    move_energy_per_slot: float = 0.55
    device_energy: float = 0.08
    cloud_energy: float = 0.14
    risk_threshold: float = 0.68
    high_value_belief: float = 0.58
    frontier_regions: Mapping[str, str] = field(default_factory=dict)
    region_capacities: Mapping[str, int] = field(default_factory=dict)

    def frontier_region(self, node_id: str) -> str:
        return self.frontier_regions.get(node_id, node_id)

    def region_capacity(self, region_id: str) -> int:
        return max(1, int(self.region_capacities.get(region_id, 1)))

    def distance(self, source: str, target: str) -> int:
        if source == target:
            return 0
        queue: deque[tuple[str, int]] = deque([(source, 0)])
        seen = {source}
        while queue:
            node, dist = queue.popleft()
            for neighbor in self.edges[node]:
                if neighbor == target:
                    return dist + 1
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, dist + 1))
        raise ValueError(f"No path between {source!r} and {target!r}")


@dataclass(frozen=True)
class GraphPendingCloud:
    ready_time: int
    robot_id: str
    frontier_ids: tuple[str, ...]
    local_choice: str | None


@dataclass(frozen=True)
class GraphAction:
    robot_id: str
    target_id: str | None = None
    query_cloud: bool = False
    wait_for_cloud: bool = False
    fallback: bool = False
    considered_frontiers: tuple[str, ...] = ()

    @staticmethod
    def hold(robot_id: str) -> "GraphAction":
        return GraphAction(robot_id=robot_id, fallback=True)


@dataclass(frozen=True)
class GraphObservation:
    time: int
    horizon: int
    robot_positions: Mapping[str, str]
    robot_busy_until: Mapping[str, int]
    robot_battery: Mapping[str, float]
    frontiers: tuple[str, ...]
    beliefs: Mapping[str, float]
    hazards: Mapping[str, float]
    uncertainty: Mapping[str, float]
    frontier_values: Mapping[str, float]
    observed_nodes: frozenset[str]
    visited_nodes: frozenset[str]
    pending_cloud: tuple[GraphPendingCloud, ...]
    detected: bool

    def idle_robots(self) -> list[str]:
        return [
            robot_id
            for robot_id, busy_until in self.robot_busy_until.items()
            if busy_until <= self.time and self.robot_battery[robot_id] > 0
        ]


@dataclass
class _GraphRobotRuntime:
    position: str
    battery: float
    busy_until: int = 0
    destination: str | None = None
    active_cloud: bool = False


class DisasterGraphSimulator:
    """Hidden-building graph simulator for cloud-device disaster VLN."""

    def __init__(self, scenario: GraphScenario, seed: int = 0):
        self.scenario = scenario
        self.rng = random.Random(seed)
        self.time = 0
        self.robots = {
            robot.id: _GraphRobotRuntime(
                position=scenario.start_node,
                battery=robot.battery,
            )
            for robot in scenario.robots
        }
        self.observed_nodes = {scenario.start_node}
        self.visited_nodes: set[str] = set()
        self.beliefs: dict[str, float] = {}
        self.hazards: dict[str, float] = {}
        self.uncertainty: dict[str, float] = {}
        self.frontier_values: dict[str, float] = {}
        self.pending_cloud: list[GraphPendingCloud] = []
        self.metrics = Metrics()
        self.detected = False
        self._cloud_used_this_slot = 0
        self._last_search_by_node: dict[str, str] = {}
        self._coverage_trace: list[tuple[int, float]] = []
        self._rescue_trace: list[tuple[int, float]] = []
        self._initialize_node(scenario.start_node)
        self._reveal_neighbors(scenario.start_node)
        self._record_progress()

    @property
    def done(self) -> bool:
        return self.detected or self.time >= self.scenario.horizon

    def frontiers(self) -> tuple[str, ...]:
        candidates: set[str] = set()
        for node in sorted(self.observed_nodes):
            for neighbor in self.scenario.edges[node]:
                if neighbor not in self.visited_nodes:
                    candidates.add(neighbor)
                    self._initialize_node(neighbor)
        return tuple(sorted(candidates))

    def observation(self) -> GraphObservation:
        frontier_ids = self.frontiers()
        return GraphObservation(
            time=self.time,
            horizon=self.scenario.horizon,
            robot_positions={rid: state.position for rid, state in self.robots.items()},
            robot_busy_until={
                rid: state.busy_until for rid, state in self.robots.items()
            },
            robot_battery={rid: state.battery for rid, state in self.robots.items()},
            frontiers=frontier_ids,
            beliefs={fid: self.beliefs[fid] for fid in frontier_ids},
            hazards={fid: self.hazards[fid] for fid in frontier_ids},
            uncertainty={fid: self.uncertainty[fid] for fid in frontier_ids},
            frontier_values={fid: self.frontier_values[fid] for fid in frontier_ids},
            observed_nodes=frozenset(self.observed_nodes),
            visited_nodes=frozenset(self.visited_nodes),
            pending_cloud=tuple(self.pending_cloud),
            detected=self.detected,
        )

    def run(self, policy: object) -> Metrics:
        while not self.done:
            self._settle()
            if self.done:
                break
            actions = policy.decide(self.observation(), self.scenario)
            self.step(actions)
        self._settle()
        self._finalize_metrics()
        return self.metrics

    def step(self, actions: Iterable[GraphAction] | Mapping[str, GraphAction]) -> None:
        action_map = dict(actions) if isinstance(actions, Mapping) else {
            action.robot_id: action for action in actions
        }
        self._cloud_used_this_slot = 0
        obs = self.observation()
        for robot_id in obs.idle_robots():
            action = action_map.get(robot_id)
            if action is None:
                continue
            self._apply_action(action, obs)
        self._grow_hazards()
        self.time += 1
        self._record_progress()

    def _settle(self) -> None:
        self._complete_arrivals()
        self._resolve_cloud()
        self._record_progress()

    def _apply_action(self, action: GraphAction, obs: GraphObservation) -> None:
        robot = self.robots[action.robot_id]
        if action.fallback or action.target_id is None:
            self.metrics.fallback_actions += 1
            self._consume_energy(action.robot_id, 0.03)
            return
        if action.target_id not in obs.frontiers:
            self.metrics.denied_actions += 1
            return

        if action.query_cloud and self._cloud_used_this_slot < self.scenario.cloud_capacity:
            self._cloud_used_this_slot += 1
            self.metrics.cloud_calls += 1
            self.metrics.model_cost += self.scenario.cloud_cost
            self._consume_energy(action.robot_id, self.scenario.cloud_energy)
            self.pending_cloud.append(
                GraphPendingCloud(
                    ready_time=self.time + self.scenario.cloud_latency,
                    robot_id=action.robot_id,
                    frontier_ids=(action.target_id,),
                    local_choice=action.target_id,
                )
            )
            if action.wait_for_cloud:
                robot.busy_until = self.time + self.scenario.cloud_latency
                robot.destination = None
                robot.active_cloud = True
                return

        self.metrics.local_calls += 1
        self._consume_energy(action.robot_id, self.scenario.device_energy)
        if self._deny_for_safety(action.target_id):
            self.metrics.denied_actions += 1
            self.metrics.fallback_actions += 1
            return

        travel = self.scenario.distance(robot.position, action.target_id)
        node = self.scenario.nodes[action.target_id]
        duration = max(1, travel + node.search_time)
        robot.destination = action.target_id
        robot.busy_until = self.time + duration
        robot.active_cloud = action.query_cloud
        self.metrics.travelled_slots += duration
        self.metrics.cumulative_risk += self.hazards[action.target_id]
        self._consume_energy(
            action.robot_id, duration * self.scenario.move_energy_per_slot
        )

    def _complete_arrivals(self) -> None:
        for robot_id, robot in self.robots.items():
            if robot.destination is None or robot.busy_until > self.time:
                continue
            node_id = robot.destination
            robot.position = node_id
            robot.destination = None
            if node_id in self._last_search_by_node:
                self.metrics.duplicated_searches += 1
            self._last_search_by_node[node_id] = robot_id
            self.visited_nodes.add(node_id)
            self.observed_nodes.add(node_id)
            self._reveal_neighbors(node_id)
            self._apply_robot_feedback(node_id)
            if node_id == self.scenario.target_node:
                self.detected = True
                self.metrics.success = True
                self.metrics.detection_time = self.time
                return

    def _resolve_cloud(self) -> None:
        ready = [call for call in self.pending_cloud if call.ready_time <= self.time]
        self.pending_cloud = [
            call for call in self.pending_cloud if call.ready_time > self.time
        ]
        for call in ready:
            candidates = tuple(
                frontier_id
                for frontier_id in self.frontiers()
                if frontier_id not in self.visited_nodes
            )
            local_choice_active = call.local_choice in candidates
            before = (
                call.local_choice
                if local_choice_active
                else self._best_frontier_for_robot(call.robot_id, candidates)
            )
            for frontier_id in call.frontier_ids:
                if frontier_id in self.scenario.nodes:
                    self._apply_cloud_result(frontier_id)
            after = self._best_frontier_for_robot(call.robot_id, candidates)
            if before is not None and after is not None and before != after:
                self.metrics.extra["decision_switches"] = (
                    self.metrics.extra.get("decision_switches", 0.0) + 1.0
                )
            if local_choice_active and after is not None and call.local_choice != after:
                self.metrics.extra["cloud_changed_local_choice"] = (
                    self.metrics.extra.get("cloud_changed_local_choice", 0.0) + 1.0
                )

    def _best_frontier_for_robot(
        self, robot_id: str, frontier_ids: Iterable[str]
    ) -> str | None:
        robot = self.robots[robot_id]
        best_id: str | None = None
        best_cost = float("inf")
        for frontier_id in frontier_ids:
            if frontier_id not in self.beliefs or frontier_id in self.visited_nodes:
                continue
            cost = graph_frontier_cost(
                self.scenario,
                robot.position,
                frontier_id,
                self.beliefs[frontier_id],
                self.hazards[frontier_id],
                self.frontier_values[frontier_id],
            )
            if cost < best_cost:
                best_cost = cost
                best_id = frontier_id
        return best_id

    def _initialize_node(self, node_id: str) -> None:
        if node_id in self.beliefs:
            return
        node = self.scenario.nodes[node_id]
        noise = self.rng.gauss(0.0, self.scenario.device_noise)
        belief = _clamp(node.target_relevance + noise, 0.02, 0.98)
        self.beliefs[node_id] = belief
        self.hazards[node_id] = _clamp(node.hazard + self.rng.gauss(0.0, 0.08))
        self.uncertainty[node_id] = _clamp(
            0.18 + abs(noise) + 0.35 * (1.0 - max(belief, 1.0 - belief)),
            0.05,
            0.95,
        )
        self.frontier_values[node_id] = 0.5 * belief - 0.25 * self.hazards[node_id]

    def _reveal_neighbors(self, node_id: str) -> None:
        for neighbor in self.scenario.edges[node_id]:
            self.observed_nodes.add(neighbor)
            self._initialize_node(neighbor)

    def _apply_cloud_result(self, node_id: str) -> None:
        node = self.scenario.nodes[node_id]
        if node_id == self.scenario.target_node:
            evidence = self.scenario.cloud_accuracy
        else:
            evidence = (1.0 - self.scenario.cloud_accuracy) * node.target_relevance
        self.beliefs[node_id] = _clamp(0.25 * self.beliefs[node_id] + 0.75 * evidence)
        self.uncertainty[node_id] = max(0.03, 0.35 * self.uncertainty[node_id])
        self.frontier_values[node_id] = (
            0.7 * self.beliefs[node_id] - 0.25 * self.hazards[node_id]
        )

    def _apply_robot_feedback(self, node_id: str) -> None:
        target_evidence = 1.0 if node_id == self.scenario.target_node else 0.02
        hazard_evidence = self.scenario.nodes[node_id].hazard
        self.beliefs[node_id] = _clamp(
            self.beliefs[node_id] + 0.55 * (target_evidence - self.beliefs[node_id])
        )
        self.hazards[node_id] = _clamp(
            self.hazards[node_id] + 0.55 * (hazard_evidence - self.hazards[node_id])
        )
        reward = 2.0 if node_id == self.scenario.target_node else -0.2 - hazard_evidence
        self.frontier_values[node_id] = (
            self.frontier_values[node_id]
            + 0.4 * (reward - self.frontier_values[node_id])
        )
        for neighbor in self.scenario.edges[node_id]:
            self._initialize_node(neighbor)
            self.frontier_values[neighbor] = _clamp(
                self.frontier_values[neighbor] + 0.15 * self.beliefs[node_id],
                -1.0,
                1.0,
            )

    def _grow_hazards(self) -> None:
        for node_id in list(self.hazards):
            if node_id not in self.visited_nodes:
                base = self.scenario.nodes[node_id].hazard
                self.hazards[node_id] = _clamp(
                    self.hazards[node_id] + self.scenario.hazard_growth * (0.2 + base)
                )

    def _deny_for_safety(self, node_id: str) -> bool:
        return (
            self.hazards[node_id] > self.scenario.risk_threshold
            and self.beliefs[node_id] < self.scenario.high_value_belief
        )

    def _consume_energy(self, robot_id: str, amount: float) -> None:
        robot = self.robots[robot_id]
        consumed = min(robot.battery, amount)
        robot.battery -= consumed
        self.metrics.energy_used += consumed

    def _finalize_metrics(self) -> None:
        time_penalty = (
            self.metrics.detection_time
            if self.metrics.detection_time is not None
            else self.scenario.horizon + 10
        )
        self.metrics.rescue_objective = (
            time_penalty
            + 7.0 * self.metrics.collisions
            + 2.8 * self.metrics.cumulative_risk
            + 1.0 * self.metrics.duplicated_searches
            + 0.85 * self.metrics.model_cost
            + 0.03 * self.metrics.energy_used
        )
        if self.metrics.success and self.metrics.travelled_slots:
            self.metrics.path_efficiency = 1.0 / self.metrics.travelled_slots
        total_nodes = max(1, len(self.scenario.nodes))
        total_rescue_value = max(
            1e-9,
            sum(node.target_relevance for node in self.scenario.nodes.values()),
        )
        self.metrics.extra["observed_ratio"] = len(self.observed_nodes) / total_nodes
        self.metrics.extra["visited_ratio"] = len(self.visited_nodes) / total_nodes
        self.metrics.extra["rescue_value_ratio"] = (
            sum(
                self.scenario.nodes[node_id].target_relevance
                for node_id in self.visited_nodes
            )
            / total_rescue_value
        )
        self.metrics.extra["coverage_auc"] = (
            mean(value for _, value in self._coverage_trace)
            if self._coverage_trace
            else 0.0
        )
        self.metrics.extra["rescue_value_auc"] = (
            mean(value for _, value in self._rescue_trace)
            if self._rescue_trace
            else 0.0
        )
        self.metrics.extra["coverage80_time"] = float(
            next(
                (
                    time
                    for time, value in self._coverage_trace
                    if value >= 0.8
                ),
                self.scenario.horizon + 10,
            )
        )

    def _record_progress(self) -> None:
        total_nodes = max(1, len(self.scenario.nodes))
        total_rescue_value = max(
            1e-9,
            sum(node.target_relevance for node in self.scenario.nodes.values()),
        )
        coverage = len(self.observed_nodes) / total_nodes
        rescue_value = (
            sum(
                self.scenario.nodes[node_id].target_relevance
                for node_id in self.visited_nodes
            )
            / total_rescue_value
        )
        if not self._coverage_trace or self._coverage_trace[-1] != (self.time, coverage):
            self._coverage_trace.append((self.time, coverage))
        if not self._rescue_trace or self._rescue_trace[-1] != (self.time, rescue_value):
            self._rescue_trace.append((self.time, rescue_value))


def graph_frontier_cost(
    scenario: GraphScenario,
    position: str,
    frontier_id: str,
    belief: float,
    hazard: float,
    value: float,
    risk_weight: float = 3.0,
    miss_weight: float = 5.0,
    value_weight: float = 1.5,
) -> float:
    travel = scenario.distance(position, frontier_id)
    node = scenario.nodes[frontier_id]
    return (
        travel
        + node.search_time
        + risk_weight * hazard
        + miss_weight * (1.0 - belief)
        - value_weight * value
    )


class GraphPolicy:
    name = "graph-policy"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        raise NotImplementedError


@dataclass(frozen=True)
class GraphAssignmentWeights:
    information: float = 1.10
    belief: float = 2.70
    frontier_value: float = 0.0
    hazard: float = 2.25
    travel: float = 0.38
    search_time: float = 0.16


DEFAULT_ASSIGNMENT_WEIGHTS = GraphAssignmentWeights()
COVERAGE_ONLY_WEIGHTS = GraphAssignmentWeights(belief=0.0, frontier_value=0.0)
SEMANTIC_ONLY_WEIGHTS = GraphAssignmentWeights(information=0.0)


def graph_information_gain(
    observation: GraphObservation, scenario: GraphScenario, frontier_id: str
) -> float:
    unseen_neighbors = sum(
        1
        for neighbor in scenario.edges[frontier_id]
        if neighbor not in observation.observed_nodes
    )
    unvisited_neighbors = sum(
        1
        for neighbor in scenario.edges[frontier_id]
        if neighbor not in observation.visited_nodes
    )
    return 1.0 + unseen_neighbors + 0.25 * unvisited_neighbors


def graph_assignment_score(
    observation: GraphObservation,
    scenario: GraphScenario,
    robot_id: str,
    frontier_id: str,
    belief: float | None = None,
    weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
) -> float:
    belief_value = observation.beliefs[frontier_id] if belief is None else belief
    hazard = observation.hazards[frontier_id]
    if hazard > scenario.risk_threshold and belief_value < scenario.high_value_belief:
        return -1_000_000.0
    position = observation.robot_positions[robot_id]
    travel = scenario.distance(position, frontier_id)
    node = scenario.nodes[frontier_id]
    return (
        weights.information * graph_information_gain(observation, scenario, frontier_id)
        + weights.belief * belief_value
        + weights.frontier_value * observation.frontier_values[frontier_id]
        - weights.hazard * hazard
        - weights.travel * travel
        - weights.search_time * node.search_time
    )


def solve_frontier_assignment(
    observation: GraphObservation,
    scenario: GraphScenario,
    belief_overrides: Mapping[str, float] | None = None,
    weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
    frontier_prices: Mapping[str, float] | None = None,
    required_frontier: str | None = None,
    blocked_frontiers: Iterable[str] = (),
) -> tuple[dict[str, str | None], float]:
    robots = observation.idle_robots()
    blocked = set(blocked_frontiers)
    frontiers = [
        frontier_id
        for frontier_id in observation.frontiers
        if frontier_id not in observation.visited_nodes
        and frontier_id not in blocked
    ]
    overrides = belief_overrides or {}
    prices = frontier_prices or {}
    if not robots or not frontiers:
        return {robot_id: None for robot_id in robots}, 0.0
    if required_frontier is not None and required_frontier not in frontiers:
        return {robot_id: None for robot_id in robots}, float("-inf")
    frontier_regions = {
        frontier_id: scenario.frontier_region(frontier_id)
        for frontier_id in frontiers
    }

    pair_scores: dict[tuple[str, str], float] = {}
    for robot_id in robots:
        for frontier_id in frontiers:
            pair_scores[(robot_id, frontier_id)] = graph_assignment_score(
                observation,
                scenario,
                robot_id,
                frontier_id,
                overrides.get(frontier_id),
                weights,
            ) + prices.get(frontier_id, 0.0)

    # Small emergency teams are solved exactly. Large synthetic instances use a
    # greedy matching fallback to keep the online controller lightweight.
    if len(frontiers) ** len(robots) > 100_000:
        assignment = {robot_id: None for robot_id in robots}
        used: set[str] = set()
        used_regions: dict[str, int] = defaultdict(int)
        value = 0.0
        if required_frontier is not None:
            required_options = [
                (pair_scores[(robot_id, required_frontier)], robot_id)
                for robot_id in robots
                if pair_scores[(robot_id, required_frontier)] > -999_999
            ]
            if not required_options:
                return assignment, float("-inf")
            score, robot_id = max(required_options)
            assignment[robot_id] = required_frontier
            used.add(required_frontier)
            used_regions[frontier_regions[required_frontier]] += 1
            value += score
        pairs = sorted(
            (
                (score, robot_id, frontier_id)
                for (robot_id, frontier_id), score in pair_scores.items()
                if score > 0 and frontier_id not in used
            ),
            reverse=True,
        )
        for score, robot_id, frontier_id in pairs:
            region_id = frontier_regions[frontier_id]
            if (
                assignment[robot_id] is None
                and frontier_id not in used
                and used_regions[region_id] < scenario.region_capacity(region_id)
            ):
                assignment[robot_id] = frontier_id
                used.add(frontier_id)
                used_regions[region_id] += 1
                value += score
        return assignment, value

    best_assignment: dict[str, str | None] = {robot_id: None for robot_id in robots}
    best_value = float("-inf") if required_frontier is not None else 0.0

    def search(
        index: int,
        used: set[str],
        used_regions: dict[str, int],
        current: dict[str, str | None],
        value: float,
    ) -> None:
        nonlocal best_assignment, best_value
        if index == len(robots):
            if (
                required_frontier is not None
                and required_frontier not in current.values()
            ):
                return
            if value > best_value:
                best_assignment = dict(current)
                best_value = value
            return
        robot_id = robots[index]
        current[robot_id] = None
        search(index + 1, used, used_regions, current, value)
        for frontier_id in frontiers:
            if frontier_id in used:
                continue
            region_id = frontier_regions[frontier_id]
            if used_regions[region_id] >= scenario.region_capacity(region_id):
                continue
            score = pair_scores[(robot_id, frontier_id)]
            if score <= -999_999:
                continue
            if score <= 0 and frontier_id != required_frontier:
                continue
            current[robot_id] = frontier_id
            used.add(frontier_id)
            used_regions[region_id] += 1
            search(index + 1, used, used_regions, current, value + score)
            used_regions[region_id] -= 1
            if used_regions[region_id] <= 0:
                del used_regions[region_id]
            used.remove(frontier_id)
        current[robot_id] = None

    search(0, set(), defaultdict(int), {}, 0.0)
    return best_assignment, best_value


def assignment_exclusion_margin(
    observation: GraphObservation,
    scenario: GraphScenario,
    frontier_id: str,
    local_value: float,
    weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
) -> float:
    _, excluded_value = solve_frontier_assignment(
        observation,
        scenario,
        weights=weights,
        blocked_frontiers=(frontier_id,),
    )
    if not math.isfinite(excluded_value):
        return float("inf")
    return max(0.0, local_value - excluded_value)


class GraphNearestFrontierPolicy(GraphPolicy):
    name = "nearest-frontier"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        actions = {}
        for robot_id in observation.idle_robots():
            position = observation.robot_positions[robot_id]
            best = min(
                (
                    frontier_id
                    for frontier_id in observation.frontiers
                    if frontier_id not in observation.visited_nodes
                ),
                key=lambda frontier_id: scenario.distance(position, frontier_id),
                default=None,
            )
            actions[robot_id] = (
                GraphAction(robot_id=robot_id, target_id=best)
                if best is not None
                else GraphAction.hold(robot_id)
            )
        return actions


class GraphInformationGainPolicy(GraphPolicy):
    name = "greedy-info-gain"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        actions = {}
        for robot_id in observation.idle_robots():
            position = observation.robot_positions[robot_id]
            best = max(
                (
                    frontier_id
                    for frontier_id in observation.frontiers
                    if frontier_id not in observation.visited_nodes
                ),
                key=lambda frontier_id: (
                    graph_information_gain(observation, scenario, frontier_id)
                    - 0.2 * scenario.distance(position, frontier_id)
                ),
                default=None,
            )
            actions[robot_id] = (
                GraphAction(robot_id=robot_id, target_id=best)
                if best is not None
                else GraphAction.hold(robot_id)
            )
        return actions


class GraphCoordinatedAssignmentPolicy(GraphPolicy):
    name = "coordinated-assignment"

    def __init__(
        self,
        weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
        name: str | None = None,
    ):
        self.weights = weights
        if name is not None:
            self.name = name

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        assignment, _ = solve_frontier_assignment(
            observation,
            scenario,
            weights=self.weights,
        )
        return {
            robot_id: GraphAction(robot_id=robot_id, target_id=frontier_id)
            if frontier_id is not None
            else GraphAction.hold(robot_id)
            for robot_id, frontier_id in assignment.items()
        }


class GraphCoverageOnlyAssignmentPolicy(GraphCoordinatedAssignmentPolicy):
    name = "no-rescue-value"

    def __init__(self):
        super().__init__(weights=COVERAGE_ONLY_WEIGHTS, name=self.name)


class GraphSemanticOnlyAssignmentPolicy(GraphCoordinatedAssignmentPolicy):
    name = "no-coverage-value"

    def __init__(self):
        super().__init__(weights=SEMANTIC_ONLY_WEIGHTS, name=self.name)


class GraphLocalPolicy(GraphPolicy):
    name = "device-only"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        return {
            robot_id: GraphAction(robot_id=robot_id, target_id=best)
            if best is not None
            else GraphAction.hold(robot_id)
            for robot_id in observation.idle_robots()
            for best in [best_graph_frontier(observation, scenario, robot_id)]
        }


class GraphCloudOnlyPolicy(GraphPolicy):
    name = "cloud-only-wait"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        actions = {}
        for robot_id in observation.idle_robots():
            best = best_graph_frontier(observation, scenario, robot_id)
            actions[robot_id] = (
                GraphAction(
                    robot_id=robot_id,
                    target_id=best,
                    query_cloud=True,
                    wait_for_cloud=True,
                    considered_frontiers=observation.frontiers,
                )
                if best is not None
                else GraphAction.hold(robot_id)
            )
        return actions


class GraphFixedCloudPolicy(GraphPolicy):
    name = "fixed-cloud"

    def __init__(self, period: int = 4):
        self.period = period

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        actions = {}
        query = observation.time % self.period == 0
        for robot_id in observation.idle_robots():
            best = best_graph_frontier(observation, scenario, robot_id)
            actions[robot_id] = (
                GraphAction(
                    robot_id=robot_id,
                    target_id=best,
                    query_cloud=query,
                    wait_for_cloud=False,
                    considered_frontiers=observation.frontiers,
                )
                if best is not None
                else GraphAction.hold(robot_id)
            )
        return actions


class GraphUncertaintyPolicy(GraphPolicy):
    name = "uncertainty-cloud"

    def __init__(self, threshold: float = 0.42):
        self.threshold = threshold

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        actions = {}
        for robot_id in observation.idle_robots():
            best = best_graph_frontier(observation, scenario, robot_id)
            if best is None:
                actions[robot_id] = GraphAction.hold(robot_id)
                continue
            query = observation.uncertainty[best] >= self.threshold
            actions[robot_id] = GraphAction(
                robot_id=robot_id,
                target_id=best,
                query_cloud=query,
                wait_for_cloud=query and observation.beliefs[best] < 0.25,
                considered_frontiers=observation.frontiers,
            )
        return actions


class GraphVDSCPolicy(GraphPolicy):
    name = "rescuebrain-vdsc"

    def __init__(
        self,
        samples: int = 24,
        min_value: float = 0.02,
        min_switch_probability: float = 0.20,
        wait_threshold: float = 0.45,
        seed: int = 0,
        weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
    ):
        self.samples = samples
        self.min_value = min_value
        self.min_switch_probability = min_switch_probability
        self.wait_threshold = wait_threshold
        self.rng = random.Random(seed)
        self.weights = weights

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        assignment, _ = solve_frontier_assignment(
            observation,
            scenario,
            weights=self.weights,
        )
        candidates: list[tuple[float, str, str, float, float]] = []
        for robot_id, frontier_id in assignment.items():
            if frontier_id is None:
                continue
            value, switch_prob = estimate_assignment_vdsc(
                observation,
                scenario,
                frontier_id,
                samples=self.samples,
                rng=self.rng,
                weights=self.weights,
            )
            index = value * switch_prob
            if value > self.min_value and switch_prob > self.min_switch_probability:
                candidates.append((index, robot_id, frontier_id, value, switch_prob))

        candidates.sort(reverse=True)
        selected = {
            robot_id: (target, value, switch_prob)
            for _, robot_id, target, value, switch_prob in candidates[
                : scenario.cloud_capacity
            ]
        }

        actions: dict[str, GraphAction] = {}
        for robot_id in observation.idle_robots():
            target = assignment.get(robot_id)
            if target is None:
                actions[robot_id] = GraphAction.hold(robot_id)
                continue
            if robot_id in selected:
                _, value, switch_prob = selected[robot_id]
                probe_risk = observation.hazards[target]
                wait = (
                    switch_prob > 0.20
                    and value > self.min_value
                    and probe_risk > self.wait_threshold
                )
                actions[robot_id] = GraphAction(
                    robot_id=robot_id,
                    target_id=target,
                    query_cloud=True,
                    wait_for_cloud=wait,
                    considered_frontiers=observation.frontiers,
                )
            else:
                actions[robot_id] = GraphAction(robot_id=robot_id, target_id=target)
        return actions


class GraphLagrangianMPCPolicy(GraphPolicy):
    name = "rescuebrain-mpc"

    def __init__(
        self,
        iterations: int = 5,
        samples: int = 24,
        step_size: float = 0.35,
        min_cloud_value: float = 0.02,
        min_change_probability: float = 0.20,
        wait_threshold: float = 0.45,
        seed: int = 0,
        weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
    ):
        self.iterations = iterations
        self.samples = samples
        self.step_size = step_size
        self.min_cloud_value = min_cloud_value
        self.min_change_probability = min_change_probability
        self.wait_threshold = wait_threshold
        self.rng = random.Random(seed)
        self.weights = weights
        self.prices: dict[str, float] = {}
        self.last_debug: dict[str, object] = {}

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        frontiers = [
            frontier_id
            for frontier_id in observation.frontiers
            if frontier_id not in observation.visited_nodes
        ]
        if not frontiers:
            self.last_debug = {
                "policy": self.name,
                "frontiers": [],
                "assignment": {},
                "selected_queries": [],
                "actions": {},
                "iterations": [],
            }
            return {robot_id: GraphAction.hold(robot_id) for robot_id in observation.idle_robots()}

        cloud_values: dict[str, float] = {}
        change_probabilities: dict[str, float] = {}
        for frontier_id in frontiers:
            value, change_probability = estimate_cloud_cognition_value(
                observation,
                scenario,
                frontier_id,
                samples=self.samples,
                rng=self.rng,
                weights=self.weights,
            )
            cloud_values[frontier_id] = value
            change_probabilities[frontier_id] = change_probability

        prices = {
            frontier_id: self.prices.get(frontier_id, 0.0)
            for frontier_id in frontiers
        }
        assignment: dict[str, str | None] = {
            robot_id: None for robot_id in observation.idle_robots()
        }
        queried: set[str] = set()
        iteration_trace: list[dict[str, object]] = []
        for iteration in range(self.iterations):
            assignment, _ = solve_frontier_assignment(
                observation,
                scenario,
                weights=self.weights,
                frontier_prices=prices,
            )
            cloud_scores = sorted(
                (
                    cloud_values[frontier_id] - prices[frontier_id],
                    frontier_id,
                )
                for frontier_id in frontiers
                if cloud_values[frontier_id] - prices[frontier_id] > self.min_cloud_value
            )
            queried = (
                {
                    frontier_id
                    for _, frontier_id in cloud_scores[-scenario.cloud_capacity :]
                }
                if scenario.cloud_capacity > 0
                else set()
            )
            supported = {
                frontier_id
                for frontier_id in assignment.values()
                if frontier_id is not None
            }
            step = self.step_size / math.sqrt(iteration + 1.0)
            for frontier_id in frontiers:
                violation = (1.0 if frontier_id in queried else 0.0) - (
                    1.0 if frontier_id in supported else 0.0
                )
                prices[frontier_id] = max(0.0, prices[frontier_id] + step * violation)
            iteration_trace.append(
                {
                    "iteration": iteration,
                    "assignment": dict(assignment),
                    "cloud_candidates": {
                        frontier_id: cloud_values[frontier_id] - prices[frontier_id]
                        for frontier_id in frontiers
                    },
                    "queried": sorted(queried),
                    "supported": sorted(supported),
                    "prices": dict(prices),
                }
            )

        self.prices = prices
        assigned_frontiers = {
            frontier_id
            for frontier_id in assignment.values()
            if frontier_id is not None
        }
        feasible_queries = sorted(
            (
                cloud_values[frontier_id] - prices[frontier_id],
                frontier_id,
            )
            for frontier_id in assigned_frontiers
            if cloud_values[frontier_id] - prices[frontier_id] > self.min_cloud_value
        )
        selected_queries = (
            {
                frontier_id
                for _, frontier_id in feasible_queries[-scenario.cloud_capacity :]
            }
            if scenario.cloud_capacity > 0
            else set()
        )

        actions: dict[str, GraphAction] = {}
        for robot_id in observation.idle_robots():
            target = assignment.get(robot_id)
            if target is None:
                actions[robot_id] = GraphAction.hold(robot_id)
                continue
            query = target in selected_queries
            wait = (
                query
                and change_probabilities[target] > self.min_change_probability
                and observation.hazards[target] > self.wait_threshold
            )
            actions[robot_id] = GraphAction(
                robot_id=robot_id,
                target_id=target,
                query_cloud=query,
                wait_for_cloud=wait,
                considered_frontiers=observation.frontiers,
            )
        self.last_debug = {
            "policy": self.name,
            "iterations": self.iterations,
            "cloud_capacity": scenario.cloud_capacity,
            "min_cloud_value": self.min_cloud_value,
            "assignment": dict(assignment),
            "selected_queries": sorted(selected_queries),
            "actions": {
                robot_id: {
                    "target": action.target_id,
                    "query_cloud": action.query_cloud,
                    "wait_for_cloud": action.wait_for_cloud,
                }
                for robot_id, action in actions.items()
            },
            "frontiers": {
                frontier_id: {
                    "belief": observation.beliefs[frontier_id],
                    "uncertainty": observation.uncertainty[frontier_id],
                    "hazard": observation.hazards[frontier_id],
                    "cloud_value": cloud_values[frontier_id],
                    "change_probability": change_probabilities[frontier_id],
                    "price": prices[frontier_id],
                    "net_cloud_value": cloud_values[frontier_id] - prices[frontier_id],
                    "region": scenario.frontier_region(frontier_id),
                    "assigned": frontier_id in assigned_frontiers,
                    "queried": frontier_id in selected_queries,
                }
                for frontier_id in frontiers
            },
            "iteration_trace": iteration_trace,
        }
        return actions


class GraphRescueBrainNoCriticalPolicy(GraphVDSCPolicy):
    name = "no-assignment-critical"

    def decide(
        self, observation: GraphObservation, scenario: GraphScenario
    ) -> dict[str, GraphAction]:
        assignment, _ = solve_frontier_assignment(
            observation,
            scenario,
            weights=self.weights,
        )
        assigned = [
            (observation.uncertainty[frontier_id], robot_id, frontier_id)
            for robot_id, frontier_id in assignment.items()
            if frontier_id is not None
        ]
        assigned.sort(reverse=True)
        selected = {
            robot_id
            for _, robot_id, _ in assigned[: scenario.cloud_capacity]
        }
        actions: dict[str, GraphAction] = {}
        for robot_id in observation.idle_robots():
            target = assignment.get(robot_id)
            if target is None:
                actions[robot_id] = GraphAction.hold(robot_id)
                continue
            query = robot_id in selected and observation.uncertainty[target] > 0.35
            actions[robot_id] = GraphAction(
                robot_id=robot_id,
                target_id=target,
                query_cloud=query,
                wait_for_cloud=False,
                considered_frontiers=observation.frontiers,
            )
        return actions


def best_graph_frontier(
    observation: GraphObservation, scenario: GraphScenario, robot_id: str
) -> str | None:
    best_id: str | None = None
    best_cost = float("inf")
    position = observation.robot_positions[robot_id]
    for frontier_id in observation.frontiers:
        if frontier_id in observation.visited_nodes:
            continue
        cost = graph_frontier_cost(
            scenario,
            position,
            frontier_id,
            observation.beliefs[frontier_id],
            observation.hazards[frontier_id],
            observation.frontier_values[frontier_id],
        )
        if cost < best_cost:
            best_cost = cost
            best_id = frontier_id
    return best_id


def estimate_vdsc(
    observation: GraphObservation,
    scenario: GraphScenario,
    robot_id: str,
    samples: int,
    rng: random.Random,
) -> tuple[float, float]:
    local_best = best_graph_frontier(observation, scenario, robot_id)
    if local_best is None:
        return 0.0, 0.0
    position = observation.robot_positions[robot_id]
    local_cost = graph_frontier_cost(
        scenario,
        position,
        local_best,
        observation.beliefs[local_best],
        observation.hazards[local_best],
        observation.frontier_values[local_best],
    )
    sampled_best_costs: list[float] = []
    switches = 0
    for _ in range(samples):
        best_id: str | None = None
        best_cost = float("inf")
        for frontier_id in observation.frontiers:
            belief = sample_cloud_belief(
                observation.beliefs[frontier_id],
                observation.uncertainty[frontier_id],
                rng,
            )
            cost = graph_frontier_cost(
                scenario,
                position,
                frontier_id,
                belief,
                observation.hazards[frontier_id],
                observation.frontier_values[frontier_id],
            )
            if cost < best_cost:
                best_cost = cost
                best_id = frontier_id
        sampled_best_costs.append(best_cost)
        if best_id != local_best:
            switches += 1
    local_uncertainty = observation.uncertainty[local_best]
    local_hazard = observation.hazards[local_best]
    consequence_bonus = 1.2 * local_uncertainty * (1.0 + local_hazard)
    delay_penalty = 0.2 * scenario.cloud_latency
    value = (
        local_cost
        - mean(sampled_best_costs)
        + consequence_bonus
        - delay_penalty
        - 0.35 * scenario.cloud_cost
    )
    return value, switches / max(1, samples)


def estimate_assignment_vdsc(
    observation: GraphObservation,
    scenario: GraphScenario,
    frontier_id: str,
    samples: int,
    rng: random.Random,
    weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
) -> tuple[float, float]:
    local_assignment, local_value = solve_frontier_assignment(
        observation,
        scenario,
        weights=weights,
    )
    if frontier_id not in set(local_assignment.values()):
        return 0.0, 0.0
    margin = assignment_exclusion_margin(
        observation,
        scenario,
        frontier_id,
        local_value,
        weights=weights,
    )
    if not math.isfinite(margin):
        return 0.0, 0.0
    improvements: list[float] = []
    switches = 0
    device_belief = observation.beliefs[frontier_id]
    switch_consequence = (
        2.5
        * observation.uncertainty[frontier_id]
        * (1.0 + observation.hazards[frontier_id])
        * (1.0 + graph_information_gain(observation, scenario, frontier_id) / 4.0)
    )
    for _ in range(samples):
        sampled_belief = sample_cloud_belief(
            device_belief,
            observation.uncertainty[frontier_id],
            rng,
        )
        correction = weights.belief * max(0.0, device_belief - sampled_belief)
        surplus = max(0.0, correction - margin)
        improvement = surplus
        if surplus > 0:
            improvement += switch_consequence
        improvements.append(improvement)
        if improvement > 0:
            switches += 1
    delay_penalty = 0.08 * scenario.cloud_latency
    value = mean(improvements) - delay_penalty - 0.15 * scenario.cloud_cost
    return value, switches / max(1, samples)


def estimate_cloud_cognition_value(
    observation: GraphObservation,
    scenario: GraphScenario,
    frontier_id: str,
    samples: int,
    rng: random.Random,
    weights: GraphAssignmentWeights = DEFAULT_ASSIGNMENT_WEIGHTS,
) -> tuple[float, float]:
    device_belief = observation.beliefs[frontier_id]
    uncertainty = observation.uncertainty[frontier_id]
    hazard = observation.hazards[frontier_id]
    information = graph_information_gain(observation, scenario, frontier_id)
    consequence = uncertainty * (1.0 + hazard) * (1.0 + information / 4.0)
    corrections: list[float] = []
    changes = 0
    decision_margin = 0.30 + 0.15 * scenario.cloud_latency
    for _ in range(samples):
        sampled_belief = sample_cloud_belief(device_belief, uncertainty, rng)
        correction = weights.belief * abs(device_belief - sampled_belief)
        corrections.append(consequence * correction)
        if correction > decision_margin:
            changes += 1
    delay_penalty = 0.08 * scenario.cloud_latency
    value = mean(corrections) - delay_penalty - 0.15 * scenario.cloud_cost
    return value, changes / max(1, samples)


def sample_cloud_belief(
    device_belief: float, uncertainty: float, rng: random.Random
) -> float:
    sharpen = 1.4
    mean_shift = (device_belief - 0.5) * sharpen
    sampled = 0.5 + mean_shift + rng.gauss(0.0, 0.35 * uncertainty)
    return _clamp(sampled, 0.01, 0.99)


def generate_graph_scenario(
    seed: int = 7,
    robots: int = 3,
    rooms: int = 16,
    horizon: int = 80,
) -> GraphScenario:
    rng = random.Random(seed)
    nodes: dict[str, GraphNode] = {
        "base": GraphNode("base", "entrance", 0.02, 0.02, 1)
    }
    kinds = ["room", "corridor", "stairwell", "storage", "exit", "hazard"]
    for idx in range(rooms):
        kind = rng.choices(
            kinds,
            weights=[0.34, 0.24, 0.12, 0.12, 0.08, 0.10],
            k=1,
        )[0]
        relevance = {
            "stairwell": rng.uniform(0.45, 0.75),
            "room": rng.uniform(0.25, 0.65),
            "corridor": rng.uniform(0.18, 0.45),
            "exit": rng.uniform(0.1, 0.35),
            "storage": rng.uniform(0.05, 0.25),
            "hazard": rng.uniform(0.05, 0.35),
        }[kind]
        hazard = rng.uniform(0.05, 0.35)
        if kind == "hazard":
            hazard = rng.uniform(0.55, 0.9)
        nodes[f"n{idx}"] = GraphNode(
            id=f"n{idx}",
            kind=kind,
            target_relevance=relevance,
            hazard=hazard,
            search_time=rng.randint(1, 3),
        )

    edge_sets: dict[str, set[str]] = {node_id: set() for node_id in nodes}
    node_ids = list(nodes)
    for node_id in node_ids[1:]:
        parent = rng.choice(node_ids[: node_ids.index(node_id)])
        edge_sets[node_id].add(parent)
        edge_sets[parent].add(node_id)
    for _ in range(max(1, rooms // 4)):
        a, b = rng.sample(node_ids[1:], 2)
        edge_sets[a].add(b)
        edge_sets[b].add(a)

    target = rng.choices(
        list(nodes),
        weights=[max(0.01, node.target_relevance) for node in nodes.values()],
        k=1,
    )[0]
    if target == "base":
        target = "n0"
    target_node = nodes[target]
    nodes[target] = GraphNode(
        id=target_node.id,
        kind=target_node.kind,
        target_relevance=max(0.85, target_node.target_relevance),
        hazard=target_node.hazard,
        search_time=target_node.search_time,
    )

    return GraphScenario(
        horizon=horizon,
        robots=tuple(Robot(id=f"r{i}", start="base") for i in range(robots)),
        nodes=nodes,
        edges={node_id: tuple(sorted(neighbors)) for node_id, neighbors in edge_sets.items()},
        target_node=target,
    )


def graph_policies() -> list[GraphPolicy]:
    return [
        GraphNearestFrontierPolicy(),
        GraphInformationGainPolicy(),
        GraphCoordinatedAssignmentPolicy(),
        GraphCoverageOnlyAssignmentPolicy(),
        GraphSemanticOnlyAssignmentPolicy(),
        GraphLocalPolicy(),
        GraphCloudOnlyPolicy(),
        GraphFixedCloudPolicy(period=4),
        GraphUncertaintyPolicy(),
        GraphRescueBrainNoCriticalPolicy(),
        GraphLagrangianMPCPolicy(),
    ]


def run_graph_experiment(
    episodes: int = 10,
    seed: int = 7,
    robots: int = 3,
    rooms: int = 16,
    horizon: int = 80,
) -> dict[str, dict[str, float]]:
    rows: dict[str, list[dict[str, float | int | bool | None]]] = defaultdict(list)
    for episode in range(episodes):
        scenario = generate_graph_scenario(
            seed=seed + episode,
            robots=robots,
            rooms=rooms,
            horizon=horizon,
        )
        for policy in graph_policies():
            sim = DisasterGraphSimulator(scenario, seed=seed + 1000 + episode)
            rows[policy.name].append(sim.run(policy).as_dict())
    return {
        name: {
            "success_rate": mean(float(row["success"]) for row in policy_rows),
            "avg_detection_time": mean(float(row["detection_time"] or horizon + 10) for row in policy_rows),
            "avg_objective": mean(float(row["rescue_objective"]) for row in policy_rows),
            "avg_cloud_calls": mean(float(row["cloud_calls"]) for row in policy_rows),
            "avg_local_calls": mean(float(row["local_calls"]) for row in policy_rows),
            "avg_risk": mean(float(row["cumulative_risk"]) for row in policy_rows),
            "avg_denied": mean(float(row["denied_actions"]) for row in policy_rows),
            "avg_switches": mean(float(row.get("decision_switches", 0.0)) for row in policy_rows),
            "avg_duplicate": mean(float(row["duplicated_searches"]) for row in policy_rows),
            "avg_observed_ratio": mean(float(row.get("observed_ratio", 0.0)) for row in policy_rows),
            "avg_visited_ratio": mean(float(row.get("visited_ratio", 0.0)) for row in policy_rows),
            "avg_coverage80_time": mean(float(row.get("coverage80_time", horizon + 10)) for row in policy_rows),
            "avg_rescue_value_ratio": mean(float(row.get("rescue_value_ratio", 0.0)) for row in policy_rows),
            "avg_rescue_value_auc": mean(float(row.get("rescue_value_auc", 0.0)) for row in policy_rows),
        }
        for name, policy_rows in rows.items()
    }


def print_graph_summary(summary: dict[str, dict[str, float]]) -> None:
    print(
        f"{'policy':<20} {'success':>8} {'detect_t':>9} {'obj':>9} "
        f"{'cloud':>7} {'risk':>7} {'dup':>6} {'cov':>6} {'rescue':>7}"
    )
    for name, row in sorted(summary.items(), key=lambda item: item[1]["avg_objective"]):
        print(
            f"{name:<20} {row['success_rate']:>8.2f} {row['avg_detection_time']:>9.2f} "
            f"{row['avg_objective']:>9.2f} {row['avg_cloud_calls']:>7.2f} "
            f"{row['avg_risk']:>7.2f} {row['avg_duplicate']:>6.2f} "
            f"{row['avg_observed_ratio']:>6.2f} {row['avg_rescue_value_ratio']:>7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run graph-based cloud-device disaster VLN experiments."
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--rooms", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = run_graph_experiment(
        episodes=args.episodes,
        seed=args.seed,
        robots=args.robots,
        rooms=args.rooms,
        horizon=args.horizon,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print_graph_summary(summary)


if __name__ == "__main__":
    main()
