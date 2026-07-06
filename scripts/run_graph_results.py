from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vln_or.graph_sim import (  # noqa: E402
    DisasterGraphSimulator,
    generate_graph_scenario,
    graph_policies,
)


SUMMARY_FIELDS = [
    "success_rate",
    "avg_detection_time",
    "avg_objective",
    "avg_cloud_calls",
    "avg_risk",
    "avg_duplicate",
    "avg_observed_ratio",
    "avg_coverage80_time",
    "avg_rescue_value_ratio",
    "avg_rescue_value_auc",
    "avg_switches",
]

POLICY_LABELS = {
    "nearest-frontier": "Nearest frontier",
    "greedy-info-gain": "Greedy information gain",
    "coordinated-assignment": "Coordinated assignment",
    "device-only": "Local-only",
    "cloud-only-wait": "Cloud-only wait",
    "fixed-cloud": "Fixed-period cloud",
    "uncertainty-cloud": "Uncertainty-only cloud",
    "rescuebrain-mpc": "RescueBrain-MPC",
    "no-rescue-value": "No rescue value",
    "no-coverage-value": "No coverage value",
    "no-assignment-critical": "No cloud-exploration coupling",
}


def mean_ci95(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    avg = mean(values)
    if len(values) < 2:
        return avg, 0.0
    return avg, 1.96 * stdev(values) / math.sqrt(len(values))


def run_rows(
    *,
    episodes: int,
    seed: int,
    robots: int,
    rooms: int,
    horizon: int,
    cloud_latency: int | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for episode in range(episodes):
        scenario = generate_graph_scenario(
            seed=seed + episode,
            robots=robots,
            rooms=rooms,
            horizon=horizon,
        )
        if cloud_latency is not None:
            scenario = replace(scenario, cloud_latency=cloud_latency)
        for policy in graph_policies():
            simulator = DisasterGraphSimulator(scenario, seed=seed + 1000 + episode)
            metrics = simulator.run(policy).as_dict()
            rows.append(
                {
                    "episode": episode,
                    "seed": seed + episode,
                    "policy": policy.name,
                    "cloud_latency": scenario.cloud_latency,
                    **metrics,
                }
            )
    return rows


def summarize(rows: list[dict[str, object]], horizon: int) -> list[dict[str, object]]:
    by_policy: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_policy.setdefault(str(row["policy"]), []).append(row)
    summary: list[dict[str, object]] = []
    for policy, policy_rows in by_policy.items():
        success_values = [float(row["success"]) for row in policy_rows]
        detection_values = [
            float(row["detection_time"] or horizon + 10) for row in policy_rows
        ]
        objective_values = [float(row["rescue_objective"]) for row in policy_rows]
        cloud_values = [float(row["cloud_calls"]) for row in policy_rows]
        risk_values = [float(row["cumulative_risk"]) for row in policy_rows]
        duplicate_values = [float(row["duplicated_searches"]) for row in policy_rows]
        observed_values = [
            float(row.get("observed_ratio", 0.0)) for row in policy_rows
        ]
        coverage80_values = [
            float(row.get("coverage80_time", horizon + 10)) for row in policy_rows
        ]
        rescue_ratio_values = [
            float(row.get("rescue_value_ratio", 0.0)) for row in policy_rows
        ]
        rescue_auc_values = [
            float(row.get("rescue_value_auc", 0.0)) for row in policy_rows
        ]
        switch_values = [
            float(row.get("decision_switches", 0.0)) for row in policy_rows
        ]
        success_avg, success_ci = mean_ci95(success_values)
        detection_avg, detection_ci = mean_ci95(detection_values)
        objective_avg, objective_ci = mean_ci95(objective_values)
        cloud_avg, cloud_ci = mean_ci95(cloud_values)
        risk_avg, risk_ci = mean_ci95(risk_values)
        duplicate_avg, duplicate_ci = mean_ci95(duplicate_values)
        observed_avg, observed_ci = mean_ci95(observed_values)
        coverage80_avg, coverage80_ci = mean_ci95(coverage80_values)
        rescue_ratio_avg, rescue_ratio_ci = mean_ci95(rescue_ratio_values)
        rescue_auc_avg, rescue_auc_ci = mean_ci95(rescue_auc_values)
        switch_avg, switch_ci = mean_ci95(switch_values)
        summary.append(
            {
                "policy": policy,
                "label": POLICY_LABELS.get(policy, policy),
                "success_rate": success_avg,
                "ci95_success_rate": success_ci,
                "avg_detection_time": detection_avg,
                "ci95_detection_time": detection_ci,
                "avg_objective": objective_avg,
                "ci95_objective": objective_ci,
                "avg_cloud_calls": cloud_avg,
                "ci95_cloud_calls": cloud_ci,
                "avg_risk": risk_avg,
                "ci95_risk": risk_ci,
                "avg_duplicate": duplicate_avg,
                "ci95_duplicate": duplicate_ci,
                "avg_observed_ratio": observed_avg,
                "ci95_observed_ratio": observed_ci,
                "avg_coverage80_time": coverage80_avg,
                "ci95_coverage80_time": coverage80_ci,
                "avg_rescue_value_ratio": rescue_ratio_avg,
                "ci95_rescue_value_ratio": rescue_ratio_ci,
                "avg_rescue_value_auc": rescue_auc_avg,
                "ci95_rescue_value_auc": rescue_auc_ci,
                "avg_switches": switch_avg,
                "ci95_switches": switch_ci,
            }
        )
    return sorted(summary, key=lambda row: float(row["avg_objective"]))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_run_config(path: Path, args: argparse.Namespace) -> None:
    config = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "command": ["python", *sys.argv],
        "parameters": vars(args),
        "policies": POLICY_LABELS,
        "summary_fields": SUMMARY_FIELDS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def write_summary_table(path: Path, summary: list[dict[str, object]]) -> None:
    table_labels = {
        "rescuebrain-mpc": "RescueBrain",
        "coordinated-assignment": "Coord. assign.",
        "device-only": "Local-only",
        "uncertainty-cloud": "Uncert.-cloud",
        "cloud-only-wait": "Cloud-wait",
        "nearest-frontier": "Nearest",
        "greedy-info-gain": "Info-gain",
        "no-rescue-value": "No rescue",
        "no-coverage-value": "No coverage",
        "no-assignment-critical": "No coupling",
    }
    selected = [
        "rescuebrain-mpc",
        "coordinated-assignment",
        "device-only",
        "uncertainty-cloud",
        "cloud-only-wait",
        "nearest-frontier",
        "greedy-info-gain",
    ]
    rows_by_policy = {str(row["policy"]): row for row in summary}
    ordered = [rows_by_policy[name] for name in selected if name in rows_by_policy]
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{2.2pt}",
        "    \\caption{Preliminary graph-based fog-of-war simulation results. Lower detection time, objective, and risk are better; higher rescue value is better.}",
        "    \\label{tab:sim_results}",
        "    \\begin{tabular}{lcccccc}",
        "        \\toprule",
        "        Policy & Succ. & Det. time & Obj. & Risk & Cloud & Rescue value\\\\",
        "        \\midrule",
    ]
    for row in ordered:
        lines.append(
            "        "
            f"{table_labels.get(str(row['policy']), str(row['label']))} & "
            f"{float(row['success_rate']):.2f} & "
            f"{float(row['avg_detection_time']):.2f} & "
            f"{float(row['avg_objective']):.2f} & "
            f"{float(row['avg_risk']):.2f} & "
            f"{float(row['avg_cloud_calls']):.2f} & "
            f"{float(row['avg_rescue_value_ratio']):.2f}\\\\"
        )
    lines.extend(
        [
            "        \\bottomrule",
            "    \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_ablation_table(path: Path, summary: list[dict[str, object]]) -> None:
    selected = [
        "rescuebrain-mpc",
        "no-assignment-critical",
        "no-rescue-value",
        "no-coverage-value",
        "coordinated-assignment",
    ]
    table_labels = {
        "rescuebrain-mpc": "Full",
        "no-assignment-critical": "No coupling",
        "no-rescue-value": "No rescue value",
        "no-coverage-value": "No coverage value",
        "coordinated-assignment": "No cloud",
    }
    rows_by_policy = {str(row["policy"]): row for row in summary}
    ordered = [rows_by_policy[name] for name in selected if name in rows_by_policy]
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{3pt}",
        "    \\caption{Ablation study of RescueBrain-MPC. Detection time is reported with 95\\% confidence intervals.}",
        "    \\label{tab:ablation_results}",
        "    \\begin{tabular}{lcccc}",
        "        \\toprule",
        "        Variant & Succ. & Det. time & Obj. & Cloud\\\\",
        "        \\midrule",
    ]
    for row in ordered:
        lines.append(
            "        "
            f"{table_labels[str(row['policy'])]} & "
            f"{float(row['success_rate']):.2f} & "
            f"{float(row['avg_detection_time']):.2f}$\\pm${float(row['ci95_detection_time']):.2f} & "
            f"{float(row['avg_objective']):.2f} & "
            f"{float(row['avg_cloud_calls']):.2f}\\\\"
        )
    lines.extend(
        [
            "        \\bottomrule",
            "    \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_bar_svg(
    path: Path,
    summary: list[dict[str, object]],
    field: str,
    title: str,
    ylabel: str,
    *,
    lower_is_better: bool = True,
) -> None:
    width, height = 980, 520
    margin_left, margin_right, margin_top, margin_bottom = 80, 30, 60, 150
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    values = [float(row[field]) for row in summary]
    max_value = max(values) if values else 1.0
    max_value = max(max_value * 1.12, 1e-6)
    bar_gap = 14
    bar_w = max(18, (plot_w - bar_gap * (len(summary) - 1)) / max(1, len(summary)))
    best_policy = str(summary[0]["policy"]) if lower_is_better else str(
        max(summary, key=lambda row: float(row[field]))["policy"]
    )
    colors = {
        "rescuebrain-mpc": "#2f6f73",
        "coordinated-assignment": "#59788e",
        "device-only": "#8a8f51",
        "cloud-only-wait": "#9c5d57",
        "fixed-cloud": "#9a7a3b",
        "uncertainty-cloud": "#7b6b9e",
        "nearest-frontier": "#777777",
        "greedy-info-gain": "#5f7f45",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{html.escape(title)}</text>',
        f'<text x="22" y="{margin_top + plot_h/2}" text-anchor="middle" transform="rotate(-90 22 {margin_top + plot_h/2})" font-family="Arial" font-size="15">{html.escape(ylabel)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
    ]
    for tick in range(5):
        value = max_value * tick / 4
        y = margin_top + plot_h - (value / max_value) * plot_h
        parts.append(f'<line x1="{margin_left-5}" y1="{y:.1f}" x2="{width-margin_right}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{margin_left-10}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>')
    for index, row in enumerate(summary):
        value = float(row[field])
        x = margin_left + index * (bar_w + bar_gap)
        h = (value / max_value) * plot_h
        y = margin_top + plot_h - h
        policy = str(row["policy"])
        color = colors.get(policy, "#777777")
        stroke = "#111" if policy == best_policy else "none"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{value:.2f}</text>')
        label = html.escape(str(row["label"]))
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{margin_top + plot_h + 22}" text-anchor="end" transform="rotate(-35 {x + bar_w/2:.1f} {margin_top + plot_h + 22})" font-family="Arial" font-size="12">{label}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_latency_svg(path: Path, rows: list[dict[str, object]]) -> None:
    width, height = 900, 500
    margin_left, margin_right, margin_top, margin_bottom = 80, 140, 50, 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    key_policies = [
        "rescuebrain-mpc",
        "coordinated-assignment",
        "uncertainty-cloud",
        "cloud-only-wait",
    ]
    points: dict[str, list[tuple[float, float]]] = {policy: [] for policy in key_policies}
    for row in rows:
        policy = str(row["policy"])
        if policy in points:
            points[policy].append(
                (float(row["cloud_latency"]), float(row["avg_detection_time"]))
            )
    latencies = sorted({x for values in points.values() for x, _ in values})
    max_y = max((y for values in points.values() for _, y in values), default=1.0) * 1.12
    min_x, max_x = min(latencies), max(latencies)
    colors = {
        "rescuebrain-mpc": "#2f6f73",
        "coordinated-assignment": "#59788e",
        "uncertainty-cloud": "#7b6b9e",
        "cloud-only-wait": "#9c5d57",
    }

    def xp(x: float) -> float:
        return margin_left + (x - min_x) / max(1e-6, max_x - min_x) * plot_w

    def yp(y: float) -> float:
        return margin_top + plot_h - y / max_y * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">Latency sensitivity</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<text x="{margin_left + plot_w/2}" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="15">Cloud latency</text>',
        f'<text x="22" y="{margin_top + plot_h/2}" text-anchor="middle" transform="rotate(-90 22 {margin_top + plot_h/2})" font-family="Arial" font-size="15">Detection time</text>',
    ]
    for latency in latencies:
        x = xp(latency)
        parts.append(f'<line x1="{x:.1f}" y1="{margin_top + plot_h}" x2="{x:.1f}" y2="{margin_top + plot_h + 5}" stroke="#333"/>')
        parts.append(f'<text x="{x:.1f}" y="{margin_top + plot_h + 23}" text-anchor="middle" font-family="Arial" font-size="12">{latency:.0f}</text>')
    for tick in range(5):
        value = max_y * tick / 4
        y = yp(value)
        parts.append(f'<line x1="{margin_left-5}" y1="{y:.1f}" x2="{width-margin_right}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{margin_left-10}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>')
    for index, policy in enumerate(key_policies):
        values = sorted(points[policy])
        if not values:
            continue
        color = colors[policy]
        path_data = " ".join(
            f"{'M' if i == 0 else 'L'} {xp(x):.1f} {yp(y):.1f}"
            for i, (x, y) in enumerate(values)
        )
        parts.append(f'<path d="{path_data}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in values:
            parts.append(f'<circle cx="{xp(x):.1f}" cy="{yp(y):.1f}" r="4" fill="{color}"/>')
        legend_y = margin_top + 25 + index * 25
        parts.append(f'<line x1="{width-margin_right+20}" y1="{legend_y}" x2="{width-margin_right+50}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{width-margin_right+58}" y="{legend_y+5}" font-family="Arial" font-size="12">{html.escape(POLICY_LABELS[policy])}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run graph simulation and create result artifacts.")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--latency-episodes", type=int, default=35)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--rooms", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--latencies", type=int, nargs="+", default=[1, 3, 5, 7])
    args = parser.parse_args()

    results_dir = ROOT / "results"
    paper_dir = ROOT / "paper"
    write_run_config(results_dir / "run_config.json", args)
    rows = run_rows(
        episodes=args.episodes,
        seed=args.seed,
        robots=args.robots,
        rooms=args.rooms,
        horizon=args.horizon,
    )
    summary = summarize(rows, args.horizon)
    write_csv(results_dir / "graph_episode_metrics.csv", rows)
    write_csv(results_dir / "graph_summary.csv", summary)
    write_summary_table(paper_dir / "table-sim_results.tex", summary)
    write_ablation_table(paper_dir / "table-ablation_results.tex", summary)
    write_bar_svg(
        results_dir / "fig_detection_time.svg",
        summary,
        "avg_detection_time",
        "Time to detection",
        "Detection time",
    )
    write_bar_svg(
        results_dir / "fig_rescue_value.svg",
        summary,
        "avg_rescue_value_ratio",
        "Rescue value discovered",
        "Rescue value ratio",
        lower_is_better=False,
    )
    write_bar_svg(
        results_dir / "fig_cloud_calls.svg",
        summary,
        "avg_cloud_calls",
        "Cloud query usage",
        "Cloud calls",
    )

    latency_summary_rows: list[dict[str, object]] = []
    for latency in args.latencies:
        latency_rows = run_rows(
            episodes=args.latency_episodes,
            seed=args.seed + 10_000 + latency * 100,
            robots=args.robots,
            rooms=args.rooms,
            horizon=args.horizon,
            cloud_latency=latency,
        )
        for row in summarize(latency_rows, args.horizon):
            latency_summary_rows.append({"cloud_latency": latency, **row})
    write_csv(results_dir / "latency_summary.csv", latency_summary_rows)
    write_latency_svg(results_dir / "fig_latency_detection.svg", latency_summary_rows)

    print(json.dumps(summary, indent=2))
    print(f"Wrote results to {results_dir}")


if __name__ == "__main__":
    main()
