# RescueBrain: Cloud-Device VLN Search-and-Rescue Optimization

This repository is a runnable research prototype for **cloud-device collaborative
vision-language navigation (VLN)** in emergency search-and-rescue with quadruped
robots.

The core question is:

> At each decision epoch, should a robot rely on a weaker onboard VLN model,
> ask a stronger cloud model about a frontier, wait for a delayed correction,
> move immediately, or trigger a safety fallback?

The current implementation follows the same decomposition used in the paper:

1. Robot feedback updates the revealed map, rescue relevance, and risk beliefs.
2. The physical problem is shortest paths on the revealed map plus a weighted
   robot-frontier assignment.
3. The cognition problem is top-`K`/knapsack cloud selection with frontier
   prices obtained by relaxing the cloud-exploration coupling constraint.
4. A receding-horizon loop executes the first command, ingests new feedback and
   delayed cloud results, then replans.

## Quick Start

```powershell
$env:PYTHONPATH="src"
python -m vln_or.experiments --episodes 20 --robots 3 --frontiers 9 --horizon 60
```

Run the graph-based dynamic disaster simulator that matches the current paper
model:

```powershell
$env:PYTHONPATH="src"
python -m vln_or.graph_sim --episodes 20 --robots 3 --rooms 16 --horizon 80
```

Generate the preliminary paper results, CSV files, and SVG figures:

```powershell
$env:PYTHONPATH="src"
python scripts/run_graph_results.py --episodes 80 --latency-episodes 35 --robots 3 --rooms 16 --horizon 80
```

The script writes:

- `results/graph_summary.csv`
- `results/graph_episode_metrics.csv`
- `results/latency_summary.csv`
- `results/run_config.json`
- `results/fig_detection_time.svg`
- `results/fig_rescue_value.svg`
- `results/fig_cloud_calls.svg`
- `results/fig_latency_detection.svg`
- `paper/table-sim_results.tex`
- `paper/table-ablation_results.tex`

Generate a lightweight animated fog-of-war demo:

```powershell
$env:PYTHONPATH="src"
python scripts/make_fog_demo.py --seed 31 --robots 3 --rooms 18 --horizon 80
```

By default, the animation continues after the first target detection so the
map-reveal process is visible. Add `--stop-on-detection` when you want a pure
search-time trace.

The demo writes:

- `results/fog_demo.svg`
- `results/fog_demo_frames/frame_*.svg`

Generate a floor-plan style fog-of-war demo. The script first abstracts the
floor plan into the same frontier/belief/distance interface used by
`GraphLagrangianMPCPolicy`, then renders the resulting RescueBrain-MPC
assignments back onto the floor plan:

```powershell
$env:PYTHONPATH="src"
python scripts/make_floorplan_demo.py --seed 8 --robots 3 --horizon 90 --max-frames 45 --instruction "Find an injured person near the medical room or lab while avoiding smoke."
```

The demo writes:

- `results/floorplan_demo.svg`
- `results/floorplan_demo_frames/frame_*.svg`

Generate a full map-opening animation that continues coverage after the victim
is found:

```powershell
$env:PYTHONPATH="src"
python scripts/make_floorplan_demo.py --seed 8 --robots 3 --horizon 700 --max-frames 300 --sensor-radius 5 --full-open --coverage-target 0.98 --instruction "Find an injured person near the medical room or lab while avoiding smoke." --out results/floorplan_full_open.svg
```

The full-opening demo writes:

- `results/floorplan_full_open.svg`
- `results/floorplan_full_open_frames/frame_*.svg`

Generate an interactive 3D building demo using the same floor-plan abstraction
and `GraphLagrangianMPCPolicy` trajectory:

```powershell
$env:PYTHONPATH="src"
python scripts/make_3d_building_demo.py --seed 8 --robots 3 --horizon 120 --max-frames 90 --sensor-radius 5 --instruction "Find an injured person near the medical room or lab while avoiding smoke."
```

The 3D demo writes:

- `results/building_3d_demo.html`
- `results/building_3d_trace.json`
- `results/vendor/three.module.js`

For deterministic screenshots, open the HTML with `?frame=<index>&play=0`.
For example, `results/building_3d_demo.html?frame=63&play=0` shows the victim
detection frame.
The right-side algorithm panel is driven by the same per-frame debug trace as
the simulator: blue assignment lines are `x_{r,f,t}`, cyan cloud beams are
`z_{f,t}`, and the panel reports the Lagrangian price/net cloud score used to
select those actions. The panel also reports the simulated onboard VLN score
and delayed cloud FSR-VLN/HMSG return so the replay is VLN-in-the-loop rather
than only a geometric planner. See
[docs/algorithm_visual_mapping.md](docs/algorithm_visual_mapping.md) for the
full reviewer-facing correspondence.

Generate the 3D full-opening version:

```powershell
$env:PYTHONPATH="src"
python scripts/make_3d_building_demo.py --seed 8 --robots 3 --horizon 700 --max-frames 220 --sensor-radius 5 --full-open --coverage-target 0.98 --instruction "Find an injured person near the medical room or lab while avoiding smoke." --out results/building_3d_full_open.html --trace-out results/building_3d_full_open_trace.json
```

After capturing representative frames, build a four-panel qualitative
storyboard:

```powershell
python scripts/make_3d_storyboard.py
```

The storyboard writes `results/building_3d_storyboard.svg`.

The floor-plan demo is a visualization adapter, not the source of the paper's
numerical table. A cloud query is still issued for one selected frontier; for
readability, the returned semantic cue is rendered as a belief update over the
room represented by that frontier. The main reported results come from
`DisasterGraphSimulator`, where each cloud request corrects exactly one
frontier.

For JSON output:

```powershell
$env:PYTHONPATH="src"
python -m vln_or.experiments --episodes 5 --json
```

Run tests:

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests
```

## What Is Implemented

- `EmergencyVLNSimulator`: discrete-time simulator for unknown-building
  semantic-frontier search.
- `DisasterGraphSimulator`: hidden-building graph simulator with sequential
  frontier reveal, device small-model beliefs, delayed cloud large-model
  cognition, and robot-feedback disaster cognition updates.
- Baselines:
  - local-only VLN
  - cloud-only VLN
  - fixed-period cloud calls
  - greedy semantic frontier
  - uncertainty-triggered cloud calls
- `GraphLagrangianMPCPolicy`: RescueBrain-MPC with Lagrangian frontier prices
  coordinating robot assignment and cloud-query selection.
- `GraphVDSCPolicy`: earlier matching-margin cloud-vetting policy kept as a
  diagnostic variant.
- `RecedingHorizonPolicy` and `ColumnOracle`: older small-instance route-column
  prototypes kept for diagnostic comparisons.
- Safety action denial: risky actions are blocked unless their semantic target
  value is high enough.

## Research Mapping

The abstraction is intentionally close to the paper:

- The **physical allocation** subproblem computes shortest-path distances on
  the revealed map and solves a weighted bipartite assignment.
- The **cloud cognition** subproblem selects cloud requests by top-`K`/knapsack
  scores after subtracting the Lagrangian frontier prices.
- The online policy repeats these two subproblems at every decision epoch, using
  the newest SLAM/VLFM-style frontier probabilities and delayed cloud model
  results.

See [docs/research_model.md](docs/research_model.md) for the mathematical model
and paper-oriented next steps. See
[docs/algorithm_visual_mapping.md](docs/algorithm_visual_mapping.md) for the
implementation-to-visualization trace mapping.
See [docs/system_architecture.md](docs/system_architecture.md) for the
HoloAgent/FSR-VLN integration plan and simulation-system architecture.
See [docs/linux_handoff.md](docs/linux_handoff.md) for the Linux handoff,
HoloAgent setup path, and next milestones.
