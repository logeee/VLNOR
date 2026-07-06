from __future__ import annotations

from .models import Action, Observation, Scenario
from .optimizer import ColumnGenerator


class Policy:
    name = "policy"

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        raise NotImplementedError


class GreedyFrontierPolicy(Policy):
    name = "greedy-frontier"

    def __init__(self, model_name: str = "local", risk_weight: float = 1.0):
        self.model_name = model_name
        self.risk_weight = risk_weight

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        actions: dict[str, Action] = {}
        taken: set[str] = set()
        for robot_id in observation.idle_robots():
            frontier_id = self._best_frontier(
                robot_id, observation, scenario, excluded=taken
            )
            if frontier_id is None:
                actions[robot_id] = Action.fallback(robot_id)
                continue
            taken.add(frontier_id)
            actions[robot_id] = Action(
                robot_id=robot_id,
                frontier_id=frontier_id,
                model_name=self.model_name,
            )
        return actions

    def _best_frontier(
        self,
        robot_id: str,
        observation: Observation,
        scenario: Scenario,
        excluded: set[str] | None = None,
    ) -> str | None:
        excluded = excluded or set()
        position = observation.robot_positions[robot_id]
        best_id: str | None = None
        best_score = float("-inf")
        for frontier_id in observation.remaining_frontiers():
            if frontier_id in excluded:
                continue
            frontier = scenario.frontier_by_id[frontier_id]
            travel = scenario.travel_time(position, frontier_id) + frontier.search_time
            score = (
                observation.frontier_probs[frontier_id] + frontier.information_gain
            ) / max(1, travel)
            score -= self.risk_weight * frontier.risk * 0.1
            if score > best_score:
                best_score = score
                best_id = frontier_id
        return best_id


class LocalOnlyPolicy(GreedyFrontierPolicy):
    name = "local-only"

    def __init__(self):
        super().__init__(model_name="local")


class CloudOnlyPolicy(GreedyFrontierPolicy):
    name = "cloud-only"

    def __init__(self, wait_for_model: bool = True):
        super().__init__(model_name="cloud")
        self.wait_for_model = wait_for_model

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        actions = super().decide(observation, scenario)
        return {
            robot_id: Action(
                robot_id=action.robot_id,
                frontier_id=action.frontier_id,
                model_name="cloud",
                wait_for_model=self.wait_for_model,
                safe_fallback=action.safe_fallback,
            )
            for robot_id, action in actions.items()
        }


class FixedPeriodicCloudPolicy(GreedyFrontierPolicy):
    name = "fixed-period-cloud"

    def __init__(self, period: int = 4):
        super().__init__(model_name="local")
        self.period = period

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        actions = super().decide(observation, scenario)
        model_name = "cloud" if observation.time % self.period == 0 else "local"
        return {
            robot_id: Action(
                robot_id=action.robot_id,
                frontier_id=action.frontier_id,
                model_name=model_name,
                wait_for_model=False,
                safe_fallback=action.safe_fallback,
            )
            for robot_id, action in actions.items()
        }


class UncertaintyCloudPolicy(GreedyFrontierPolicy):
    name = "uncertainty-cloud"

    def __init__(self, uncertainty_band: tuple[float, float] = (0.18, 0.42)):
        super().__init__(model_name="local")
        self.low, self.high = uncertainty_band

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        actions = super().decide(observation, scenario)
        upgraded: dict[str, Action] = {}
        for robot_id, action in actions.items():
            if action.frontier_id is None:
                upgraded[robot_id] = action
                continue
            probability = observation.frontier_probs[action.frontier_id]
            model_name = "cloud" if self.low <= probability <= self.high else "local"
            upgraded[robot_id] = Action(
                robot_id=robot_id,
                frontier_id=action.frontier_id,
                model_name=model_name,
                wait_for_model=model_name == "cloud" and probability < 0.25,
            )
        return upgraded


class RecedingHorizonPolicy(Policy):
    name = "receding-horizon"

    def __init__(self, generator: ColumnGenerator | None = None):
        self.generator = generator or ColumnGenerator(depth=2, candidate_limit=5)

    def decide(self, observation: Observation, scenario: Scenario) -> dict[str, Action]:
        columns = self.generator.generate(observation, scenario)
        selected = self.generator.select_greedy(columns, scenario)
        return {
            robot_id: column.first_action for robot_id, column in selected.items()
        }
