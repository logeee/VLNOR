from __future__ import annotations

import random

from .models import Frontier, ModelProfile, Robot, Scenario


def default_models() -> dict[str, ModelProfile]:
    """Default device/cloud model profiles used in experiments."""

    return {
        "local": ModelProfile(
            name="local",
            accuracy=0.58,
            latency=0,
            call_cost=0.0,
            energy_cost=0.35,
            capacity_per_slot=999,
            is_remote=False,
        ),
        "cloud": ModelProfile(
            name="cloud",
            accuracy=0.9,
            latency=3,
            call_cost=1.8,
            energy_cost=0.12,
            capacity_per_slot=1,
            is_remote=True,
        ),
    }


def generate_random_scenario(
    seed: int = 7,
    robots: int = 3,
    frontiers: int = 9,
    horizon: int = 60,
) -> Scenario:
    """Generate a repeatable abstract unknown-building search scenario."""

    rng = random.Random(seed)
    frontier_items: list[Frontier] = []
    raw_probs = [rng.uniform(0.08, 0.55) for _ in range(frontiers)]
    total_prob = sum(raw_probs)

    for idx in range(frontiers):
        frontier_items.append(
            Frontier(
                id=f"f{idx}",
                label=f"semantic-frontier-{idx}",
                base_target_prob=raw_probs[idx] / total_prob,
                risk=rng.betavariate(2.0, 4.5),
                search_time=rng.randint(1, 3),
                information_gain=rng.uniform(0.08, 0.35),
            )
        )

    target_frontier = rng.choices(
        [frontier.id for frontier in frontier_items],
        weights=[frontier.base_target_prob for frontier in frontier_items],
        k=1,
    )[0]

    robot_items = tuple(
        Robot(id=f"r{idx}", battery=100.0, start="base", risk_tolerance=0.58)
        for idx in range(robots)
    )

    nodes = ["base", *(frontier.id for frontier in frontier_items)]
    travel_times: dict[tuple[str, str], int] = {}
    for i, source in enumerate(nodes):
        for target in nodes[i + 1 :]:
            if source == "base" or target == "base":
                duration = rng.randint(2, 8)
            else:
                duration = rng.randint(1, 7)
            travel_times[(source, target)] = duration
            travel_times[(target, source)] = duration

    return Scenario(
        horizon=horizon,
        robots=robot_items,
        frontiers=tuple(frontier_items),
        models=default_models(),
        travel_times=travel_times,
        target_frontier_id=target_frontier,
    )
