from __future__ import annotations

import argparse
import json
from collections import defaultdict
from statistics import mean

from .models import Metrics
from .policies import (
    CloudOnlyPolicy,
    FixedPeriodicCloudPolicy,
    LocalOnlyPolicy,
    RecedingHorizonPolicy,
    UncertaintyCloudPolicy,
)
from .scenarios import generate_random_scenario
from .simulator import EmergencyVLNSimulator


def build_policies() -> list[object]:
    return [
        LocalOnlyPolicy(),
        CloudOnlyPolicy(wait_for_model=True),
        FixedPeriodicCloudPolicy(period=4),
        UncertaintyCloudPolicy(),
        RecedingHorizonPolicy(),
    ]


def run_episode(policy: object, seed: int, robots: int, frontiers: int, horizon: int) -> Metrics:
    scenario = generate_random_scenario(
        seed=seed, robots=robots, frontiers=frontiers, horizon=horizon
    )
    simulator = EmergencyVLNSimulator(scenario, seed=seed + 1009)
    return simulator.run(policy)


def run_experiment(
    episodes: int,
    seed: int,
    robots: int,
    frontiers: int,
    horizon: int,
) -> dict[str, dict[str, float]]:
    aggregates: dict[str, list[dict[str, float | int | bool | None]]] = defaultdict(list)
    for episode in range(episodes):
        episode_seed = seed + episode
        for policy in build_policies():
            metrics = run_episode(policy, episode_seed, robots, frontiers, horizon)
            aggregates[getattr(policy, "name", policy.__class__.__name__)].append(
                metrics.as_dict()
            )

    summary: dict[str, dict[str, float]] = {}
    for policy_name, rows in aggregates.items():
        summary[policy_name] = {
            "success_rate": mean(float(row["success"]) for row in rows),
            "avg_detection_time": mean(
                float(row["detection_time"] or horizon + 10) for row in rows
            ),
            "avg_rescue_objective": mean(float(row["rescue_objective"]) for row in rows),
            "avg_cloud_calls": mean(float(row["cloud_calls"]) for row in rows),
            "avg_local_calls": mean(float(row["local_calls"]) for row in rows),
            "avg_collisions": mean(float(row["collisions"]) for row in rows),
            "avg_denied_actions": mean(float(row["denied_actions"]) for row in rows),
            "avg_energy_used": mean(float(row["energy_used"]) for row in rows),
        }
    return summary


def print_table(summary: dict[str, dict[str, float]]) -> None:
    columns = [
        "policy",
        "success",
        "detect_t",
        "objective",
        "cloud",
        "local",
        "collide",
        "denied",
        "energy",
    ]
    print(
        f"{columns[0]:<22} {columns[1]:>8} {columns[2]:>9} {columns[3]:>10} "
        f"{columns[4]:>7} {columns[5]:>7} {columns[6]:>8} "
        f"{columns[7]:>8} {columns[8]:>8}"
    )
    for policy_name, row in sorted(
        summary.items(), key=lambda item: item[1]["avg_rescue_objective"]
    ):
        print(
            f"{policy_name:<22} "
            f"{row['success_rate']:>8.2f} "
            f"{row['avg_detection_time']:>9.2f} "
            f"{row['avg_rescue_objective']:>10.2f} "
            f"{row['avg_cloud_calls']:>7.2f} "
            f"{row['avg_local_calls']:>7.2f} "
            f"{row['avg_collisions']:>8.2f} "
            f"{row['avg_denied_actions']:>8.2f} "
            f"{row['avg_energy_used']:>8.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run cloud-device VLN search-and-rescue scheduling experiments."
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--frontiers", type=int, default=9)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    args = parser.parse_args()

    summary = run_experiment(
        episodes=args.episodes,
        seed=args.seed,
        robots=args.robots,
        frontiers=args.frontiers,
        horizon=args.horizon,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print_table(summary)


if __name__ == "__main__":
    main()
