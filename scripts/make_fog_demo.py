from __future__ import annotations

import argparse
import html
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vln_or.graph_sim import (  # noqa: E402
    DisasterGraphSimulator,
    GraphAction,
    GraphLagrangianMPCPolicy,
    generate_graph_scenario,
)


def graph_layout(scenario: object) -> dict[str, tuple[float, float]]:
    start = scenario.start_node
    depth = {start: 0}
    order = {start: 0}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in scenario.edges[node]:
            if neighbor in depth:
                continue
            depth[neighbor] = depth[node] + 1
            order[neighbor] = len(order)
            queue.append(neighbor)

    by_depth: dict[int, list[str]] = {}
    for node, d in depth.items():
        by_depth.setdefault(d, []).append(node)
    for nodes in by_depth.values():
        nodes.sort(key=lambda node: order[node])

    layout: dict[str, tuple[float, float]] = {}
    x_gap = 135
    y_gap = 78
    for d, nodes in by_depth.items():
        total_h = (len(nodes) - 1) * y_gap
        for i, node in enumerate(nodes):
            layout[node] = (70 + d * x_gap, 80 + i * y_gap - total_h / 2)
    return layout


def capture_frame(
    simulator: DisasterGraphSimulator,
    actions: dict[str, GraphAction],
) -> dict[str, object]:
    observation = simulator.observation()
    return {
        "time": observation.time,
        "observed": set(observation.observed_nodes),
        "visited": set(observation.visited_nodes),
        "frontiers": set(observation.frontiers),
        "positions": dict(observation.robot_positions),
        "actions": actions,
        "detected": observation.detected,
    }


def run_trace(
    *,
    seed: int,
    robots: int,
    rooms: int,
    horizon: int,
    max_frames: int,
    stop_on_detection: bool,
) -> tuple[object, list[dict[str, object]]]:
    scenario = generate_graph_scenario(seed=seed, robots=robots, rooms=rooms, horizon=horizon)
    simulator = DisasterGraphSimulator(scenario, seed=seed + 1000)
    policy = GraphLagrangianMPCPolicy(seed=seed + 2000)
    frames: list[dict[str, object]] = []
    while simulator.time < scenario.horizon and len(frames) < max_frames:
        simulator._settle()
        if stop_on_detection and simulator.detected:
            break
        observation = simulator.observation()
        actions = policy.decide(observation, scenario)
        frames.append(capture_frame(simulator, actions))
        simulator.step(actions)
    simulator._settle()
    frames.append(capture_frame(simulator, {}))
    return scenario, frames


def frame_svg(
    scenario: object,
    layout: dict[str, tuple[float, float]],
    frame: dict[str, object],
    width: float,
    height: float,
) -> str:
    observed = frame["observed"]
    visited = frame["visited"]
    frontiers = frame["frontiers"]
    positions = frame["positions"]
    actions = frame["actions"]
    detected = bool(frame["detected"])
    parts: list[str] = []
    parts.append(f'<rect width="{width}" height="{height}" fill="#f7f7f4"/>')
    parts.append(
        f'<text x="24" y="34" font-family="Arial" font-size="22" font-weight="700">RescueBrain fog-of-war demo</text>'
    )
    parts.append(
        f'<text x="24" y="58" font-family="Arial" font-size="14" fill="#444">t={frame["time"]}  target={"detected" if detected else "hidden"}  cloud queries marked in teal</text>'
    )
    for a, neighbors in scenario.edges.items():
        for b in neighbors:
            if a > b:
                continue
            xa, ya = layout[a]
            xb, yb = layout[b]
            known = a in observed and b in observed
            stroke = "#a9b0b8" if known else "#1d1d1d"
            opacity = "0.65" if known else "0.18"
            parts.append(
                f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="{stroke}" stroke-width="2" opacity="{opacity}"/>'
            )
    target_ids = {
        action.target_id
        for action in actions.values()
        if action.target_id is not None
    }
    queried_ids = {
        action.target_id
        for action in actions.values()
        if action.query_cloud and action.target_id is not None
    }
    for node_id, node in scenario.nodes.items():
        x, y = layout[node_id]
        if node_id not in observed:
            fill = "#111111"
            stroke = "#111111"
            label = "?"
            text_color = "#eeeeee"
            opacity = "0.95"
        elif node_id in visited:
            fill = "#dcefd8"
            stroke = "#4f8a4f"
            label = node.kind[:2]
            text_color = "#1f3b1f"
            opacity = "1"
        else:
            fill = "#dbe6ee"
            stroke = "#6b7f91"
            label = node.kind[:2]
            text_color = "#26333d"
            opacity = "1"
        if node_id in frontiers:
            stroke = "#d9822b"
        if node_id in target_ids:
            stroke = "#315f9b"
        if node_id in queried_ids:
            stroke = "#008b8b"
        radius = 17
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="3" opacity="{opacity}"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y+4:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="{text_color}">{html.escape(label)}</text>'
        )
        if node_id == scenario.target_node and node_id in visited:
            parts.append(
                f'<text x="{x:.1f}" y="{y-23:.1f}" text-anchor="middle" font-family="Arial" font-size="18" fill="#b3261e">+</text>'
            )
    offsets = [(-10, -26), (10, -26), (0, -42), (-20, -42)]
    for index, (robot_id, node_id) in enumerate(sorted(positions.items())):
        x, y = layout[node_id]
        dx, dy = offsets[index % len(offsets)]
        parts.append(
            f'<rect x="{x+dx-7:.1f}" y="{y+dy-7:.1f}" width="14" height="14" rx="2" fill="#315f9b"/>'
        )
        parts.append(
            f'<text x="{x+dx:.1f}" y="{y+dy+4:.1f}" text-anchor="middle" font-family="Arial" font-size="9" fill="white">{html.escape(robot_id[-1])}</text>'
        )
    legend_x = width - 230
    legend_y = 28
    legend = [
        ("#111111", "unknown"),
        ("#dbe6ee", "observed"),
        ("#dcefd8", "visited"),
        ("#d9822b", "frontier"),
        ("#008b8b", "cloud query"),
    ]
    for i, (color, text) in enumerate(legend):
        y = legend_y + i * 22
        parts.append(f'<rect x="{legend_x}" y="{y}" width="14" height="14" fill="{color}" stroke="#333"/>')
        parts.append(f'<text x="{legend_x+22}" y="{y+12}" font-family="Arial" font-size="12" fill="#333">{text}</text>')
    return "\n".join(parts)


def write_animated_svg(
    path: Path,
    scenario: object,
    frames: list[dict[str, object]],
    layout: dict[str, tuple[float, float]],
) -> None:
    xs = [x for x, _ in layout.values()]
    ys = [y for _, y in layout.values()]
    width = max(xs) + 280
    height = max(ys) + 120
    n = len(frames)
    duration = max(4.0, n * 0.45)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
    ]
    for i, frame in enumerate(frames):
        values = ["0"] * (n + 1)
        values[i] = "1"
        values[i + 1] = "1"
        key_times = [f"{j/n:.4f}" for j in range(n + 1)]
        parts.append(f'<g opacity="0">')
        parts.append(
            f'<animate attributeName="opacity" dur="{duration:.2f}s" repeatCount="indefinite" values="{";".join(values)}" keyTimes="{";".join(key_times)}"/>'
        )
        parts.append(frame_svg(scenario, layout, frame, width, height))
        parts.append("</g>")
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_frames(
    out_dir: Path,
    scenario: object,
    frames: list[dict[str, object]],
    layout: dict[str, tuple[float, float]],
) -> None:
    xs = [x for x, _ in layout.values()]
    ys = [y for _, y in layout.values()]
    width = max(xs) + 280
    height = max(ys) + 120
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("frame_*.svg"):
        stale.unlink()
    for i, frame in enumerate(frames):
        content = frame_svg(scenario, layout, frame, width, height)
        (out_dir / f"frame_{i:03d}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">\n{content}\n</svg>',
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an animated fog-of-war SVG demo.")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--rooms", type=int, default=18)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--max-frames", type=int, default=34)
    parser.add_argument(
        "--stop-on-detection",
        action="store_true",
        help="Stop the animation when the target is found. By default the demo continues to show map reveal.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fog_demo.svg")
    args = parser.parse_args()

    scenario, frames = run_trace(
        seed=args.seed,
        robots=args.robots,
        rooms=args.rooms,
        horizon=args.horizon,
        max_frames=args.max_frames,
        stop_on_detection=args.stop_on_detection,
    )
    layout = graph_layout(scenario)
    write_animated_svg(args.out, scenario, frames, layout)
    write_frames(args.out.with_suffix("").with_name("fog_demo_frames"), scenario, frames, layout)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
