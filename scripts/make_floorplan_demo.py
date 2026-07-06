from __future__ import annotations

import argparse
import html
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vln_or.graph_sim import (  # noqa: E402
    GraphAction,
    GraphLagrangianMPCPolicy,
    GraphNode,
    GraphObservation,
    GraphPendingCloud,
    GraphScenario,
)
from vln_or.models import Robot as ModelRobot  # noqa: E402


Cell = tuple[int, int]


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def cells(self) -> set[Cell]:
        return {
            (x, y)
            for x in range(self.x, self.x + self.w)
            for y in range(self.y, self.y + self.h)
        }

    def center(self) -> Cell:
        return (self.x + self.w // 2, self.y + self.h // 2)


@dataclass(frozen=True)
class Room:
    name: str
    kind: str
    rect: Rect
    doors: tuple[Cell, ...]


@dataclass(frozen=True)
class VlnInstruction:
    text: str
    room_weights: dict[str, float]


@dataclass(frozen=True)
class VlnResult:
    backend: str
    query: str
    cell: Cell
    room: str
    room_kind: str
    object_label: str
    target_pose: Cell
    score: float
    confidence: float
    latency: int
    model_tier: str

    @property
    def uncertainty(self) -> float:
        return max(0.02, min(0.98, 1.0 - self.confidence))

    def payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "query": self.query,
            "cell": [self.cell[0], self.cell[1]],
            "room": self.room,
            "room_kind": self.room_kind,
            "object": self.object_label,
            "target_pose": [self.target_pose[0], self.target_pose[1]],
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "latency": self.latency,
            "model_tier": self.model_tier,
        }


@dataclass
class Robot:
    robot_id: str
    position: Cell
    target: Cell | None = None
    path: list[Cell] | None = None


@dataclass
class Frame:
    time: int
    observed: set[Cell]
    frontiers: set[Cell]
    abstract_frontiers: set[Cell]
    robots: list[Robot]
    assignments: dict[str, Cell]
    cloud_queries: set[Cell]
    waiting: set[str]
    detected: bool
    trails: dict[str, list[Cell]]
    algorithm: dict[str, object] | None = None


@dataclass
class FloorPlan:
    width: int
    height: int
    rooms: list[Room]
    corridors: list[Rect]
    free: set[Cell]
    risky: set[Cell]
    victim: Cell
    start: Cell
    instruction: VlnInstruction


def parse_instruction(text: str) -> VlnInstruction:
    lowered = text.lower()
    weights = {
        "medical": 0.86,
        "lab": 0.68,
        "office": 0.48,
        "stairs": 0.36,
        "exit": 0.34,
        "storage": 0.18,
        "utility": 0.16,
        "corridor": 0.24,
    }
    if "medical" in lowered or "injured" in lowered or "victim" in lowered:
        weights.update({"medical": 0.96, "lab": 0.66, "office": 0.44})
    if "lab" in lowered or "smoke" in lowered or "chemical" in lowered:
        weights.update({"lab": 0.92, "medical": max(weights["medical"], 0.62)})
    if "exit" in lowered or "evacu" in lowered:
        weights.update({"exit": 0.95, "stairs": 0.72, "corridor": 0.48})
    if "stair" in lowered or "floor" in lowered:
        weights.update({"stairs": 0.92, "corridor": 0.48})
    return VlnInstruction(text=text, room_weights=weights)


def build_floor_plan(seed: int, instruction_text: str) -> FloorPlan:
    rng = random.Random(seed)
    rooms = [
        Room("Office A", "office", Rect(3, 3, 10, 11), ((8, 14),)),
        Room("Storage", "storage", Rect(15, 3, 9, 11), ((20, 14),)),
        Room("Lab", "lab", Rect(29, 3, 12, 11), ((34, 14),)),
        Room("Stairs", "stairs", Rect(43, 3, 8, 11), ((46, 14),)),
        Room("Office B", "office", Rect(3, 20, 11, 10), ((8, 19),)),
        Room("Medical", "medical", Rect(16, 20, 8, 9), ((20, 19),)),
        Room("Utility", "utility", Rect(29, 20, 11, 9), ((34, 19),)),
        Room("Exit", "exit", Rect(42, 20, 9, 10), ((46, 19),)),
    ]
    corridors = [
        Rect(2, 15, 50, 4),
        Rect(25, 6, 4, 25),
        Rect(22, 30, 10, 3),
    ]
    free: set[Cell] = set()
    for rect in corridors:
        free |= rect.cells()
    for room in rooms:
        free |= room.rect.cells()
        free.update(room.doors)

    risky = {
        (x, y)
        for x in range(31, 39)
        for y in range(20, 26)
        if rng.random() < 0.55
    }
    risky |= {(17, 24), (18, 24), (19, 24)}
    victim_candidates = list(Rect(16, 20, 8, 9).cells() | Rect(29, 3, 12, 11).cells())
    victim = rng.choice(sorted(victim_candidates))
    return FloorPlan(
        width=54,
        height=35,
        rooms=rooms,
        corridors=corridors,
        free=free,
        risky=risky,
        victim=victim,
        start=(26, 32),
        instruction=parse_instruction(instruction_text),
    )


def neighbors(cell: Cell) -> list[Cell]:
    x, y = cell
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def bfs_path(free: set[Cell], start: Cell, goal: Cell) -> list[Cell]:
    if start == goal:
        return [start]
    queue: deque[Cell] = deque([start])
    parent: dict[Cell, Cell | None] = {start: None}
    while queue:
        cell = queue.popleft()
        for nxt in neighbors(cell):
            if nxt not in free or nxt in parent:
                continue
            parent[nxt] = cell
            if nxt == goal:
                path = [nxt]
                while path[-1] != start:
                    prev = parent[path[-1]]
                    if prev is None:
                        break
                    path.append(prev)
                path.reverse()
                return path
            queue.append(nxt)
    return [start]


def multi_source_distance(free: set[Cell], starts: list[Cell]) -> dict[Cell, int]:
    queue: deque[Cell] = deque(starts)
    dist = {start: 0 for start in starts}
    while queue:
        cell = queue.popleft()
        for nxt in neighbors(cell):
            if nxt not in free or nxt in dist:
                continue
            dist[nxt] = dist[cell] + 1
            queue.append(nxt)
    return dist


def reveal(plan: FloorPlan, observed: set[Cell], centers: list[Cell], radius: int) -> None:
    for center in centers:
        if center not in plan.free:
            continue
        queue: deque[tuple[Cell, int]] = deque([(center, 0)])
        seen = {center}
        observed.add(center)
        while queue:
            cell, dist = queue.popleft()
            if dist >= radius:
                continue
            for nxt in neighbors(cell):
                if nxt in seen or nxt not in plan.free:
                    continue
                seen.add(nxt)
                observed.add(nxt)
                queue.append((nxt, dist + 1))


def frontier_cells(plan: FloorPlan, observed: set[Cell]) -> set[Cell]:
    return {
        cell
        for cell in observed
        if any(n in plan.free and n not in observed for n in neighbors(cell))
    }


def room_for_cell(plan: FloorPlan, cell: Cell) -> Room | None:
    x, y = cell
    for room in plan.rooms:
        rect = room.rect
        if rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h:
            return room
    return None


def semantic_region_id(plan: FloorPlan, cell: Cell) -> str:
    room = room_for_cell(plan, cell)
    if room is not None:
        return f"room:{room.name}"
    return f"cell:{cell[0]}:{cell[1]}"


def instruction_room_kind(plan: FloorPlan, cell: Cell) -> str:
    room = room_for_cell(plan, cell)
    return room.kind if room else "corridor"


def instruction_relevance(plan: FloorPlan, cell: Cell) -> float:
    return plan.instruction.room_weights.get(instruction_room_kind(plan, cell), 0.2)


def local_vln_value(plan: FloorPlan, cell: Cell, rng: random.Random) -> tuple[float, float]:
    """Noisy onboard VLN score conditioned on the language instruction."""

    base = instruction_relevance(plan, cell)
    if cell in plan.risky:
        base = max(0.05, base - 0.08)
    noisy = max(0.02, min(0.98, base + rng.uniform(-0.18, 0.18)))
    uncertainty = 1.0 - abs(noisy - 0.5) * 2.0
    return noisy, uncertainty


def information_gain(plan: FloorPlan, cell: Cell, observed: set[Cell], radius: int) -> int:
    x, y = cell
    gain = 0
    r2 = radius * radius
    for xx in range(x - radius, x + radius + 1):
        for yy in range(y - radius, y + radius + 1):
            c = (xx, yy)
            if not (0 <= xx < plan.width and 0 <= yy < plan.height):
                continue
            if c not in observed and (xx - x) ** 2 + (yy - y) ** 2 <= r2:
                gain += 1
    return gain


def cluster_frontiers(
    plan: FloorPlan,
    frontiers: set[Cell],
    observed: set[Cell],
    sensor_radius: int,
    max_frontiers: int,
) -> set[Cell]:
    """Compress raw frontier pixels into semantic frontier representatives."""

    remaining = set(frontiers)
    representatives: list[tuple[float, Cell]] = []
    while remaining:
        seed = min(remaining)
        queue: deque[Cell] = deque([seed])
        component = {seed}
        remaining.remove(seed)
        while queue:
            cell = queue.popleft()
            for nxt in neighbors(cell):
                if nxt in remaining:
                    remaining.remove(nxt)
                    component.add(nxt)
                    queue.append(nxt)

        best = max(
            component,
            key=lambda cell: (
                information_gain(plan, cell, observed, sensor_radius),
                -1.0 if cell in plan.risky else 0.0,
                -cell[1],
                -cell[0],
            ),
        )
        component_score = (
            information_gain(plan, best, observed, sensor_radius)
            + 0.04 * len(component)
            - (2.0 if best in plan.risky else 0.0)
        )
        representatives.append((component_score, best))
    representatives.sort(reverse=True)
    return {cell for _, cell in representatives[:max_frontiers]}


def true_rescue_relevance(plan: FloorPlan, cell: Cell) -> float:
    return instruction_relevance(plan, cell)


class SimulatedHMSGVLNService:
    """HoloAgent-shaped VLN service for simulation and later backend swap.

    The local tier mimics an onboard CLIP-style scorer. The cloud tier mimics
    an FSR-VLN/HMSG query that returns a room/object hypothesis, waypoint pose,
    confidence, and latency.
    """

    def __init__(self, plan: FloorPlan, rng: random.Random, cloud_latency: int) -> None:
        self.plan = plan
        self.rng = rng
        self.cloud_latency = cloud_latency

    def _room_fields(self, cell: Cell) -> tuple[str, str, Cell]:
        room = room_for_cell(self.plan, cell)
        if room is None:
            return "corridor", "corridor", cell
        return room.name, room.kind, room.rect.center()

    def local_score(self, cell: Cell) -> VlnResult:
        base = instruction_relevance(self.plan, cell)
        if cell in self.plan.risky:
            base = max(0.05, base - 0.08)
        noisy = max(0.02, min(0.98, base + self.rng.uniform(-0.18, 0.18)))
        confidence = max(0.18, min(0.82, 1.0 - abs(noisy - base) - 0.22))
        room_name, room_kind, target_pose = self._room_fields(cell)
        return VlnResult(
            backend="onboard-clip",
            query=self.plan.instruction.text,
            cell=cell,
            room=room_name,
            room_kind=room_kind,
            object_label="unknown",
            target_pose=target_pose,
            score=noisy,
            confidence=confidence,
            latency=0,
            model_tier="local",
        )

    def cloud_query(self, cell: Cell) -> VlnResult:
        base = true_rescue_relevance(self.plan, cell)
        refined = max(0.02, min(0.98, 0.92 * base + 0.08 * self.rng.random()))
        room_name, room_kind, target_pose = self._room_fields(cell)
        victim_room = room_for_cell(self.plan, self.plan.victim)
        cell_room = room_for_cell(self.plan, cell)
        if victim_room is not None and cell_room is not None and victim_room.name == cell_room.name:
            object_label = "injured_person_candidate"
            target_pose = cell
            refined = max(refined, 0.88)
        elif room_kind in {"medical", "lab", "stairs", "exit"}:
            object_label = f"{room_kind}_region"
        else:
            object_label = "low_priority_region"
        return VlnResult(
            backend="fsr-vln-hmsg",
            query=self.plan.instruction.text,
            cell=cell,
            room=room_name,
            room_kind=room_kind,
            object_label=object_label,
            target_pose=target_pose,
            score=refined,
            confidence=max(0.72, min(0.96, 0.82 + 0.12 * self.rng.random())),
            latency=self.cloud_latency,
            model_tier="cloud",
        )


class KnownFloorPlanScenario:
    """GraphScenario view whose distance metric uses only revealed free space."""

    def __init__(self, base: GraphScenario, allowed_ids: set[str]) -> None:
        self._base = base
        self.allowed_ids = allowed_ids

    def __getattr__(self, name: str) -> object:
        return getattr(self._base, name)

    def distance(self, source: str, target: str) -> int:
        if source == target:
            return 0
        if source not in self.allowed_ids or target not in self.allowed_ids:
            return 10_000
        queue: deque[tuple[str, int]] = deque([(source, 0)])
        seen = {source}
        while queue:
            node, dist = queue.popleft()
            for neighbor in self._base.edges[node]:
                if neighbor not in self.allowed_ids or neighbor in seen:
                    continue
                if neighbor == target:
                    return dist + 1
                seen.add(neighbor)
                queue.append((neighbor, dist + 1))
        return 10_000


class FloorPlanGraphAdapter:
    """Map a floor plan to the abstract graph observation used by RescueBrain."""

    def __init__(
        self,
        plan: FloorPlan,
        *,
        robots_count: int,
        horizon: int,
        seed: int,
        cloud_capacity: int = 2,
        cloud_latency: int = 3,
    ) -> None:
        self.plan = plan
        self.rng = random.Random(seed)
        self.cloud_latency = cloud_latency
        self.vln_service = SimulatedHMSGVLNService(plan, self.rng, cloud_latency)
        self.pending: list[GraphPendingCloud] = []
        self.cloud_returns: list[dict[str, object]] = []
        self.cloud_return_history: list[dict[str, object]] = []
        self.id_to_cell = {self.cell_id(cell): cell for cell in sorted(plan.free)}
        self.beliefs: dict[str, float] = {}
        self.uncertainty: dict[str, float] = {}
        self.local_vln: dict[str, VlnResult] = {}
        self.hazards: dict[str, float] = {}
        nodes: dict[str, GraphNode] = {}
        edges: dict[str, tuple[str, ...]] = {}
        frontier_regions: dict[str, str] = {}
        for cell in sorted(plan.free):
            cell_id = self.cell_id(cell)
            true_value = instruction_relevance(plan, cell)
            local_result = self.vln_service.local_score(cell)
            self.local_vln[cell_id] = local_result
            self.beliefs[cell_id] = local_result.score
            self.uncertainty[cell_id] = local_result.uncertainty
            self.hazards[cell_id] = self.hazard_value(cell)
            room = room_for_cell(plan, cell)
            frontier_regions[cell_id] = semantic_region_id(plan, cell)
            nodes[cell_id] = GraphNode(
                id=cell_id,
                kind=room.kind if room else "corridor",
                target_relevance=true_value,
                hazard=self.hazards[cell_id],
                search_time=1,
            )
            edges[cell_id] = tuple(
                self.cell_id(nxt) for nxt in neighbors(cell) if nxt in plan.free
            )
        self.scenario = GraphScenario(
            horizon=horizon,
            robots=tuple(ModelRobot(id=f"R{i + 1}", start=self.cell_id(plan.start)) for i in range(robots_count)),
            nodes=nodes,
            edges=edges,
            target_node=self.cell_id(plan.victim),
            start_node=self.cell_id(plan.start),
            cloud_latency=cloud_latency,
            cloud_capacity=cloud_capacity,
            risk_threshold=0.78,
            high_value_belief=0.58,
            frontier_regions=frontier_regions,
            region_capacities={semantic_region_id(plan, room.rect.center()): 1 for room in plan.rooms},
        )

    @staticmethod
    def cell_id(cell: Cell) -> str:
        return f"c_{cell[0]}_{cell[1]}"

    def cell(self, cell_id: str) -> Cell:
        return self.id_to_cell[cell_id]

    def hazard_value(self, cell: Cell) -> float:
        if cell in self.plan.risky:
            return 0.86
        if any(n in self.plan.risky for n in neighbors(cell)):
            return 0.42
        return 0.08

    def settle_cloud(self, time: int) -> None:
        self.cloud_returns = []
        ready = [call for call in self.pending if call.ready_time <= time]
        self.pending = [call for call in self.pending if call.ready_time > time]
        for call in ready:
            for frontier_id in call.frontier_ids:
                if frontier_id not in self.id_to_cell:
                    continue
                cell = self.cell(frontier_id)
                cloud_result = self.vln_service.cloud_query(cell)
                event = {
                    "time": time,
                    "robot_id": call.robot_id,
                    "frontier": [cell[0], cell[1]],
                    "result": cloud_result.payload(),
                }
                self.cloud_returns.append(event)
                self.cloud_return_history.append(event)
                room = room_for_cell(self.plan, cell)
                cells = (
                    room.rect.cells() & self.plan.free
                    if room is not None
                    else {cell, *[n for n in neighbors(cell) if n in self.plan.free]}
                )
                for target_cell in cells:
                    target_id = self.cell_id(target_cell)
                    target_truth = true_rescue_relevance(self.plan, target_cell)
                    corrected = 0.72 * cloud_result.score + 0.28 * target_truth
                    self.beliefs[target_id] = 0.85 * corrected + 0.15 * self.beliefs[target_id]
                    self.uncertainty[target_id] = min(
                        self.uncertainty[target_id],
                        max(0.04, 1.0 - cloud_result.confidence),
                    )

    def submit_cloud(self, time: int, action: GraphAction) -> None:
        if not action.query_cloud or action.target_id is None:
            return
        self.pending.append(
            GraphPendingCloud(
                ready_time=time + self.cloud_latency,
                robot_id=action.robot_id,
                frontier_ids=(action.target_id,),
                local_choice=action.target_id,
            )
        )

    def scenario_for(
        self,
        observed: set[Cell],
        robots: list[Robot],
        abstract_frontiers: set[Cell],
    ) -> KnownFloorPlanScenario:
        allowed = set(observed) | set(abstract_frontiers)
        allowed.update(robot.position for robot in robots)
        return KnownFloorPlanScenario(
            self.scenario,
            {self.cell_id(cell) for cell in allowed},
        )

    def observation(
        self,
        *,
        time: int,
        horizon: int,
        robots: list[Robot],
        robot_busy_until: dict[str, int],
        abstract_frontiers: set[Cell],
        observed: set[Cell],
        visited: set[Cell],
        sensor_radius: int,
        detected: bool,
    ) -> GraphObservation:
        frontier_ids = tuple(self.cell_id(cell) for cell in sorted(abstract_frontiers))
        robot_positions = {
            robot.robot_id: self.cell_id(robot.position) for robot in robots
        }
        robot_busy = {
            robot.robot_id: robot_busy_until.get(robot.robot_id, 0)
            for robot in robots
        }
        robot_battery = {robot.robot_id: 100.0 for robot in robots}
        frontier_values = {}
        for cell in abstract_frontiers:
            cell_id = self.cell_id(cell)
            gain = information_gain(self.plan, cell, observed, sensor_radius)
            frontier_values[cell_id] = (
                0.5 * self.beliefs[cell_id]
                + min(1.0, gain / 24.0)
                - 0.25 * self.hazards[cell_id]
            )
        return GraphObservation(
            time=time,
            horizon=horizon,
            robot_positions=robot_positions,
            robot_busy_until=robot_busy,
            robot_battery=robot_battery,
            frontiers=frontier_ids,
            beliefs={cell_id: self.beliefs[cell_id] for cell_id in frontier_ids},
            hazards={cell_id: self.hazards[cell_id] for cell_id in frontier_ids},
            uncertainty={cell_id: self.uncertainty[cell_id] for cell_id in frontier_ids},
            frontier_values=frontier_values,
            observed_nodes=frozenset(self.cell_id(cell) for cell in observed),
            visited_nodes=frozenset(self.cell_id(cell) for cell in visited),
            pending_cloud=tuple(self.pending),
            detected=detected,
        )


def algorithm_debug_for_frame(
    adapter: FloorPlanGraphAdapter,
    debug: dict[str, object],
) -> dict[str, object]:
    def cell_payload(frontier_id: str | None) -> list[int] | None:
        if frontier_id is None or frontier_id not in adapter.id_to_cell:
            return None
        x, y = adapter.cell(frontier_id)
        return [x, y]

    frontiers: dict[str, object] = {}
    raw_frontiers = debug.get("frontiers", {})
    if isinstance(raw_frontiers, dict):
        for frontier_id, values in raw_frontiers.items():
            if not isinstance(frontier_id, str) or frontier_id not in adapter.id_to_cell:
                continue
            cell = cell_payload(frontier_id)
            if not isinstance(values, dict) or cell is None:
                continue
            local_vln = adapter.local_vln.get(frontier_id)
            frontiers[f"{cell[0]},{cell[1]}"] = {
                "cell": cell,
                "belief": round(float(values.get("belief", 0.0)), 4),
                "uncertainty": round(float(values.get("uncertainty", 0.0)), 4),
                "hazard": round(float(values.get("hazard", 0.0)), 4),
                "cloud_value": round(float(values.get("cloud_value", 0.0)), 4),
                "change_probability": round(
                    float(values.get("change_probability", 0.0)), 4
                ),
                "price": round(float(values.get("price", 0.0)), 4),
                "net_cloud_value": round(float(values.get("net_cloud_value", 0.0)), 4),
                "region": values.get("region", ""),
                "local_vln": local_vln.payload() if local_vln is not None else {},
                "assigned": bool(values.get("assigned", False)),
                "queried": bool(values.get("queried", False)),
            }

    assignment = {
        robot_id: cell_payload(frontier_id)
        for robot_id, frontier_id in dict(debug.get("assignment", {})).items()
    }
    actions = {}
    raw_actions = debug.get("actions", {})
    if isinstance(raw_actions, dict):
        for robot_id, values in raw_actions.items():
            if not isinstance(values, dict):
                continue
            actions[robot_id] = {
                "target": cell_payload(values.get("target")),
                "query_cloud": bool(values.get("query_cloud", False)),
                "wait_for_cloud": bool(values.get("wait_for_cloud", False)),
            }

    selected_queries = [
        cell
        for cell in (cell_payload(item) for item in debug.get("selected_queries", []))
        if cell is not None
    ]
    top_frontiers = sorted(
        frontiers.values(),
        key=lambda item: float(item["net_cloud_value"]),
        reverse=True,
    )[:6]
    return {
        "policy": debug.get("policy", "unknown"),
        "iterations": debug.get("iterations", 0),
        "cloud_capacity": debug.get("cloud_capacity", 0),
        "min_cloud_value": debug.get("min_cloud_value", 0.0),
        "primary_assignment": dict(assignment),
        "assignment": assignment,
        "selected_queries": selected_queries,
        "actions": actions,
        "local_probes": {},
        "vln": {
            "local_backend": "onboard-clip",
            "cloud_backend": "fsr-vln-hmsg",
            "cloud_returns": list(adapter.cloud_returns),
        },
        "frontiers": frontiers,
        "top_frontiers": top_frontiers,
    }


def refresh_algorithm_debug_after_probes(
    *,
    algorithm_debug: dict[str, object],
    assignments: dict[str, Cell],
    cloud_queries: set[Cell],
    local_probes: dict[str, Cell],
) -> None:
    final_assignment = {
        robot_id: [cell[0], cell[1]]
        for robot_id, cell in sorted(assignments.items())
    }
    algorithm_debug["assignment"] = final_assignment
    algorithm_debug["selected_queries"] = [
        [cell[0], cell[1]] for cell in sorted(cloud_queries)
    ]
    algorithm_debug["local_probes"] = {
        robot_id: [cell[0], cell[1]]
        for robot_id, cell in sorted(local_probes.items())
    }
    raw_actions = algorithm_debug.get("actions", {})
    actions = raw_actions if isinstance(raw_actions, dict) else {}
    for robot_id, cell in final_assignment.items():
        action = actions.get(robot_id, {})
        if not isinstance(action, dict):
            action = {}
        action["target"] = cell
        action["local_probe"] = robot_id in local_probes
        if robot_id in local_probes:
            action["query_cloud"] = False
            action["wait_for_cloud"] = False
        actions[robot_id] = action
    algorithm_debug["actions"] = actions


def simulate_floorplan(
    *,
    seed: int,
    instruction_text: str,
    robots_count: int,
    horizon: int,
    max_frames: int,
    sensor_radius: int,
    full_open: bool = False,
    coverage_target: float = 0.98,
) -> tuple[FloorPlan, list[Frame]]:
    plan = build_floor_plan(seed, instruction_text)
    adapter = FloorPlanGraphAdapter(
        plan,
        robots_count=robots_count,
        horizon=horizon,
        seed=seed + 17,
    )
    policy = GraphLagrangianMPCPolicy(samples=12, seed=seed + 2000)
    starts = [
        plan.start,
        (plan.start[0] - 1, plan.start[1]),
        (plan.start[0] + 1, plan.start[1]),
        (plan.start[0], plan.start[1] - 1),
    ]
    robots = [
        Robot(f"R{i + 1}", starts[i % len(starts)])
        for i in range(robots_count)
    ]
    observed: set[Cell] = set()
    visited: set[Cell] = {robot.position for robot in robots}
    robot_busy_until = {robot.robot_id: 0 for robot in robots}
    trails = {robot.robot_id: [robot.position] for robot in robots}
    detected = False
    frames: list[Frame] = []

    reveal(plan, observed, [robot.position for robot in robots], sensor_radius)
    for time in range(horizon):
        adapter.settle_cloud(time)
        frontiers = frontier_cells(plan, observed)
        abstract_frontiers = cluster_frontiers(
            plan,
            frontiers,
            observed,
            sensor_radius,
            max_frontiers=18,
        )
        observation = adapter.observation(
            time=time,
            horizon=horizon,
            robots=robots,
            robot_busy_until=robot_busy_until,
            abstract_frontiers=abstract_frontiers,
            observed=observed,
            visited=visited,
            sensor_radius=sensor_radius,
            detected=detected,
        )
        known_scenario = adapter.scenario_for(observed, robots, abstract_frontiers)
        actions = policy.decide(observation, known_scenario)
        algorithm_debug = algorithm_debug_for_frame(adapter, policy.last_debug)
        assignments: dict[str, Cell] = {}
        cloud_queries: set[Cell] = set()
        waiting: set[str] = {
            robot_id
            for robot_id, busy_until in robot_busy_until.items()
            if busy_until > time
        }
        for action in actions.values():
            if action.target_id is None:
                continue
            target = adapter.cell(action.target_id)
            assignments[action.robot_id] = target
            if action.query_cloud:
                cloud_queries.add(target)
                adapter.submit_cloud(time, action)
            if action.wait_for_cloud:
                robot_busy_until[action.robot_id] = max(
                    robot_busy_until[action.robot_id],
                    time + adapter.cloud_latency,
                )
                waiting.add(action.robot_id)
        local_probes = add_coverage_fallback(
            plan=plan,
            robots=robots,
            observed=observed,
            abstract_frontiers=abstract_frontiers,
            assignments=assignments,
            waiting=waiting,
            sensor_radius=sensor_radius,
        )
        refresh_algorithm_debug_after_probes(
            algorithm_debug=algorithm_debug,
            assignments=assignments,
            cloud_queries=cloud_queries,
            local_probes=local_probes,
        )
        for robot in robots:
            target = assignments.get(robot.robot_id)
            robot.target = target
            if target is None or robot.robot_id in waiting:
                robot.path = [robot.position]
            else:
                known_free = set(observed) | {robot.position, target}
                robot.path = bfs_path(known_free, robot.position, target)
        frames.append(
            Frame(
                time=time,
                observed=set(observed),
                frontiers=set(frontiers),
                abstract_frontiers=set(abstract_frontiers),
                robots=[
                    Robot(r.robot_id, r.position, r.target, list(r.path or []))
                    for r in robots
                ],
                assignments=dict(assignments),
                cloud_queries=set(cloud_queries),
                waiting=set(waiting),
                detected=detected,
                trails={rid: list(path) for rid, path in trails.items()},
                algorithm=algorithm_debug,
            )
        )
        if len(frames) >= max_frames:
            break
        for robot in robots:
            if robot.robot_id in waiting:
                continue
            if robot.path and len(robot.path) > 1:
                robot.position = robot.path[1]
                trails[robot.robot_id].append(robot.position)
                visited.add(robot.position)
        reveal(plan, observed, [robot.position for robot in robots], sensor_radius)
        if plan.victim in observed:
            detected = True
        if full_open and coverage_ratio(plan, observed) >= coverage_target:
            break
    adapter.settle_cloud(horizon)
    final_frontiers = frontier_cells(plan, observed)
    final_abstract_frontiers = cluster_frontiers(
        plan,
        final_frontiers,
        observed,
        sensor_radius,
        max_frontiers=18,
    )
    frames.append(
        Frame(
            time=min(horizon, len(frames)),
            observed=set(observed),
            frontiers=final_frontiers,
            abstract_frontiers=final_abstract_frontiers,
            robots=[Robot(r.robot_id, r.position, r.target, list(r.path or [])) for r in robots],
            assignments={},
            cloud_queries=set(),
            waiting=set(),
            detected=detected,
            trails={rid: list(path) for rid, path in trails.items()},
            algorithm=None,
        )
    )
    return plan, frames


def distance(a: Cell, b: Cell) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def add_coverage_fallback(
    *,
    plan: FloorPlan,
    robots: list[Robot],
    observed: set[Cell],
    abstract_frontiers: set[Cell],
    assignments: dict[str, Cell],
    waiting: set[str],
    sensor_radius: int,
) -> dict[str, Cell]:
    """Assign uncommitted robots to safe device-side local probing frontiers."""

    local_probes: dict[str, Cell] = {}
    used = set(assignments.values())
    used_regions = {semantic_region_id(plan, cell) for cell in used}
    known_free = set(observed) | set(abstract_frontiers)
    for robot in sorted(robots, key=lambda item: item.robot_id):
        if robot.robot_id in assignments or robot.robot_id in waiting:
            continue
        candidates: list[tuple[int, int, Cell]] = []
        for frontier in abstract_frontiers:
            if frontier in used:
                continue
            region_id = semantic_region_id(plan, frontier)
            if region_id in used_regions:
                continue
            path = bfs_path(known_free | {robot.position, frontier}, robot.position, frontier)
            if frontier != robot.position and len(path) <= 1:
                continue
            candidates.append(
                (
                    len(path),
                    -information_gain(plan, frontier, observed, sensor_radius),
                    frontier,
                )
            )
        if not candidates:
            continue
        _, _, target = min(candidates)
        assignments[robot.robot_id] = target
        local_probes[robot.robot_id] = target
        used.add(target)
        used_regions.add(semantic_region_id(plan, target))
    return local_probes


def coverage_ratio(plan: FloorPlan, observed: set[Cell]) -> float:
    return len(observed & plan.free) / max(1, len(plan.free))


def cell_rect(cell: Cell, cell_size: int, ox: int, oy: int, pad: float = 0.0) -> tuple[float, float, float, float]:
    x, y = cell
    return (
        ox + x * cell_size + pad,
        oy + y * cell_size + pad,
        cell_size - 2 * pad,
        cell_size - 2 * pad,
    )


def svg_rect(cell: Cell, cell_size: int, ox: int, oy: int, *, fill: str, opacity: float = 1.0, pad: float = 0.0) -> str:
    x, y, w, h = cell_rect(cell, cell_size, ox, oy, pad)
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" opacity="{opacity:.3f}"/>'


def svg_floorplan(plan: FloorPlan, frame: Frame, cell_size: int = 16) -> str:
    ox, oy = 36, 82
    map_w = plan.width * cell_size
    map_h = plan.height * cell_size
    width = map_w + 310
    height = map_h + 118
    parts: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#f5f4ef"/>',
        f'<text x="34" y="30" font-family="Arial" font-size="23" font-weight="700">RescueBrain floor-plan VLN fog-of-war demo</text>',
        (
            f'<text x="34" y="54" font-family="Arial" font-size="13" fill="#333">'
            f'VLN instruction: {html.escape(plan.instruction.text)}</text>'
        ),
        (
            f'<text x="34" y="74" font-family="Arial" font-size="13" fill="#444">'
            f't={frame.time}  victim={"detected" if frame.detected else "hidden"}  '
            f'orange=frontier  rings=VLN-scored planner frontiers  teal=cloud VLN correction</text>'
        ),
    ]

    parts.append(
        f'<rect x="{ox}" y="{oy}" width="{map_w}" height="{map_h}" fill="#ddd8cf" stroke="#3c3a35" stroke-width="2"/>'
    )
    for rect in plan.corridors:
        parts.append(
            f'<rect x="{ox + rect.x * cell_size}" y="{oy + rect.y * cell_size}" '
            f'width="{rect.w * cell_size}" height="{rect.h * cell_size}" '
            f'fill="#f8f7f1" stroke="#69645c" stroke-width="1.2"/>'
        )
    for room in plan.rooms:
        rect = room.rect
        fill = {
            "medical": "#f5e7e6",
            "lab": "#e7eef6",
            "stairs": "#eee9f5",
            "exit": "#e9f3e5",
            "office": "#f6efe1",
            "storage": "#eee9dd",
            "utility": "#eee7df",
        }.get(room.kind, "#f7f4ec")
        parts.append(
            f'<rect x="{ox + rect.x * cell_size}" y="{oy + rect.y * cell_size}" '
            f'width="{rect.w * cell_size}" height="{rect.h * cell_size}" '
            f'fill="{fill}" stroke="#252525" stroke-width="2"/>'
        )
        for door in room.doors:
            x, y, w, h = cell_rect(door, cell_size, ox, oy, 1)
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#f8f7f1" stroke="#d89a45" stroke-width="1"/>'
            )

    for cell in plan.risky & frame.observed:
        parts.append(svg_rect(cell, cell_size, ox, oy, fill="#d95f18", opacity=0.34, pad=1.0))
    for cell in frame.frontiers:
        parts.append(svg_rect(cell, cell_size, ox, oy, fill="#e98a28", opacity=0.34, pad=2.0))
    for cell in frame.abstract_frontiers:
        x, y = cell
        belief_color = "#2f855a" if instruction_relevance(plan, cell) >= 0.65 else "#c46c1b"
        parts.append(
            f'<circle cx="{ox + (x + 0.5) * cell_size}" cy="{oy + (y + 0.5) * cell_size}" '
            f'r="8" fill="none" stroke="{belief_color}" stroke-width="2"/>'
        )
    for cell in plan.free - frame.observed:
        parts.append(svg_rect(cell, cell_size, ox, oy, fill="#101114", opacity=0.88))

    for room in plan.rooms:
        room_cells = room.rect.cells()
        if len(room_cells & frame.observed) < max(8, len(room_cells) // 5):
            continue
        cx, cy = room.rect.center()
        parts.append(
            f'<text x="{ox + (cx + 0.5) * cell_size}" y="{oy + (cy + 0.5) * cell_size}" '
            f'text-anchor="middle" font-family="Arial" font-size="12" fill="#333">{html.escape(room.name)}</text>'
        )

    if plan.victim in frame.observed or frame.detected:
        vx, vy = plan.victim
        color = "#b3261e" if frame.detected else "#7b2e2e"
        parts.append(
            f'<circle cx="{ox + (vx + 0.5) * cell_size}" cy="{oy + (vy + 0.5) * cell_size}" r="7" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{ox + (vx + 0.5) * cell_size}" y="{oy + (vy - 0.1) * cell_size}" '
            f'text-anchor="middle" font-family="Arial" font-size="16" fill="{color}" font-weight="700">+</text>'
        )

    colors = ["#276fbf", "#2f855a", "#8d5a9e", "#b76e22"]
    for index, robot in enumerate(frame.robots):
        color = colors[index % len(colors)]
        trail = frame.trails.get(robot.robot_id, [])
        for x, y in trail:
            parts.append(
                f'<circle cx="{ox + (x + 0.5) * cell_size:.1f}" '
                f'cy="{oy + (y + 0.5) * cell_size:.1f}" r="2.3" '
                f'fill="{color}" opacity="0.42"/>'
            )
        if robot.path and len(robot.path) > 1:
            for x, y in robot.path[1:]:
                parts.append(
                    f'<circle cx="{ox + (x + 0.5) * cell_size:.1f}" '
                    f'cy="{oy + (y + 0.5) * cell_size:.1f}" r="2.2" '
                    f'fill="{color}" opacity="0.55"/>'
                )
            parts.append(
                f'<circle cx="{ox + (robot.path[-1][0] + 0.5) * cell_size:.1f}" '
                f'cy="{oy + (robot.path[-1][1] + 0.5) * cell_size:.1f}" r="5" '
                f'fill="none" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
        rx, ry = robot.position
        parts.append(
            f'<circle cx="{ox + (rx + 0.5) * cell_size}" cy="{oy + (ry + 0.5) * cell_size}" r="9" fill="{color}" stroke="white" stroke-width="2"/>'
        )
        if robot.robot_id in frame.waiting:
            parts.append(
                f'<circle cx="{ox + (rx + 0.5) * cell_size}" cy="{oy + (ry + 0.5) * cell_size}" '
                f'r="13" fill="none" stroke="#008b8b" stroke-width="2" stroke-dasharray="4 3"/>'
            )
        parts.append(
            f'<text x="{ox + (rx + 0.5) * cell_size}" y="{oy + (ry + 0.82) * cell_size}" '
            f'text-anchor="middle" font-family="Arial" font-size="9" fill="white">{html.escape(robot.robot_id[-1])}</text>'
        )

    for cell in frame.cloud_queries:
        x, y = cell
        parts.append(
            f'<circle cx="{ox + (x + 0.5) * cell_size}" cy="{oy + (y + 0.5) * cell_size}" '
            f'r="11" fill="none" stroke="#008b8b" stroke-width="3"/>'
        )

    legend_x = ox + map_w + 30
    legend_y = oy + 12
    parts.append(f'<text x="{legend_x}" y="{legend_y}" font-family="Arial" font-size="17" font-weight="700">Legend</text>')
    legend = [
        ("#101114", "unobserved fog"),
        ("#f8f7f1", "revealed corridor"),
        ("#e98a28", "frontier"),
        ("#2f855a", "high VLN relevance"),
        ("#008b8b", "cloud VLN query"),
        ("#d95f18", "risk/smoke"),
        ("#b3261e", "victim signal"),
    ]
    for i, (color, label) in enumerate(legend):
        y = legend_y + 28 + i * 24
        parts.append(f'<rect x="{legend_x}" y="{y - 12}" width="16" height="16" fill="{color}" stroke="#333" opacity="0.9"/>')
        parts.append(f'<text x="{legend_x + 24}" y="{y + 1}" font-family="Arial" font-size="13" fill="#333">{html.escape(label)}</text>')
    parts.append(
        f'<text x="{legend_x}" y="{legend_y + 196}" font-family="Arial" font-size="12" fill="#555">'
        f'Observed cells: {len(frame.observed)}/{len(plan.free)}</text>'
    )
    return "\n".join(parts)


def write_animated_svg(path: Path, plan: FloorPlan, frames: list[Frame]) -> None:
    cell_size = 16
    width = plan.width * cell_size + 310
    height = plan.height * cell_size + 118
    n = len(frames)
    duration = max(5.0, n * 0.42)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    ]
    for i, frame in enumerate(frames):
        values = ["0"] * (n + 1)
        values[i] = "1"
        values[i + 1] = "1"
        key_times = [f"{j / n:.4f}" for j in range(n + 1)]
        parts.append('<g opacity="0">')
        parts.append(
            f'<animate attributeName="opacity" dur="{duration:.2f}s" repeatCount="indefinite" '
            f'values="{";".join(values)}" keyTimes="{";".join(key_times)}"/>'
        )
        parts.append(svg_floorplan(plan, frame, cell_size))
        parts.append("</g>")
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_frames(out_dir: Path, plan: FloorPlan, frames: list[Frame]) -> None:
    cell_size = 16
    width = plan.width * cell_size + 310
    height = plan.height * cell_size + 118
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("frame_*.svg"):
        stale.unlink()
    for i, frame in enumerate(frames):
        content = svg_floorplan(plan, frame, cell_size)
        (out_dir / f"frame_{i:03d}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n{content}\n</svg>',
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a floor-plan style fog-of-war demo.")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument(
        "--instruction",
        default="Find an injured person near the medical room or lab while avoiding smoke.",
        help="Natural-language VLN/search instruction used to score semantic frontiers.",
    )
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=90)
    parser.add_argument("--max-frames", type=int, default=45)
    parser.add_argument("--sensor-radius", type=int, default=5)
    parser.add_argument(
        "--full-open",
        action="store_true",
        help="After rescue detection, continue a coverage sweep to show the full fog-opening process.",
    )
    parser.add_argument("--coverage-target", type=float, default=0.98)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "floorplan_demo.svg")
    args = parser.parse_args()

    plan, frames = simulate_floorplan(
        seed=args.seed,
        instruction_text=args.instruction,
        robots_count=args.robots,
        horizon=args.horizon,
        max_frames=args.max_frames,
        sensor_radius=args.sensor_radius,
        full_open=args.full_open,
        coverage_target=args.coverage_target,
    )
    write_animated_svg(args.out, plan, frames)
    write_frames(args.out.with_name(f"{args.out.stem}_frames"), plan, frames)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
