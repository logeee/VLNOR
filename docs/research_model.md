# RescueBrain Research Model

## One-Sentence Framing

**RescueBrain is a cloud-assisted disaster cognition and scheduling system that
uses quadruped robots to open the fog of war in unknown buildings and find
victims early.**

## Abstract Problem

The hidden building is represented by an unknown graph. At time `t`, the system
knows only the revealed subgraph, the frontier set, robot states, local semantic
beliefs, safety beliefs, pending cloud requests, and latency estimates. Sensors
such as LiDAR, cameras, and life-detection devices are implementation channels
for updating this belief; they are not hard-coded into the abstract OR model.

At each decision epoch, the scheduler chooses:

- which frontier each idle robot should visit;
- which frontiers deserve cloud large-model cognition;
- whether a robot should wait for the cloud result or safely probe nearby;
- whether an unsafe action should be denied.

## Core Tradeoff

The cloud model is not useful just because the local model is uncertain. It is
useful when delayed semantic correction is coupled to a physical exploration
decision. This is the paper's main algorithmic insight:

```text
cloud value - frontier price
    vs.
robot exploration value + frontier price
```

The key constraint is `cloud_query(frontier) <= robot_visits(frontier)`. Relaxing
it gives a Lagrangian frontier price. This separates the controller into three
classical pieces:

1. **Belief update:** robot feedback updates map, rescue relevance, and risk.
2. **Frontier assignment:** a weighted bipartite matching assigns robots to
   frontiers using information gain, rescue belief, travel time, risk, battery
   cost, and the Lagrangian frontier price. In the floor-plan system, frontiers
   also inherit a semantic region label, so ordinary rooms have capacity one
   per MPC step and robots avoid duplicate room searches.
3. **Cloud cognition:** a top-`K`/knapsack rule selects cloud requests using
   delayed cloud value minus the same frontier price.
4. **Device-only probing:** robots without a high-value primary assignment keep
   moving toward safe, non-duplicate local frontiers using onboard perception
   only, so limited cloud value does not imply physical idling.

The frontier price is updated by a subgradient rule. The outer layer is model
predictive control: run these steps at every epoch, execute the first action,
ingest new robot feedback and delayed cloud results, then replan.

## Offline Benchmark and Complexity

The deployable policy is non-clairvoyant. It never sees the hidden graph,
future observations, or the true victim location. For evaluation, an offline
hindsight problem can be solved on small instances as an upper bound.

The offline problem is NP-hard by reduction from team orienteering: if cloud
queries, hazards, and semantic uncertainty are removed, the remaining task is to
select reward-bearing frontiers for multiple robots under travel-time budgets,
which contains team orienteering as a special case.

## Implemented Prototype

- `DisasterGraphSimulator`: hidden graph, sequential frontier reveal, local
  semantic beliefs, delayed cloud correction, hazards, and rescue-value traces.
- `GraphLagrangianMPCPolicy`: RescueBrain-MPC with Lagrangian frontier prices.
- `GraphVDSCPolicy`: earlier matching-margin cloud-query policy kept for
  diagnostic comparisons.
- Baselines: nearest frontier, greedy information gain, local-only, cloud-only
  wait, fixed cloud calls, uncertainty-only cloud calls, and ablations.
- Reproducible artifacts: result CSVs, LaTeX tables, SVG figures, and animated
  fog-of-war demo frames.
- `make_floorplan_demo.py`: a floor-plan adapter with rooms, corridors, doors,
  risk regions, robot trails, frontiers, and cloud-query markers. It maps a
  building-like grid into the abstract RescueBrain interface:
  `floor plan -> frontier representatives, beliefs, risks, distances ->
  GraphLagrangianMPCPolicy actions -> floor-plan overlay`.
  This demo is visual: a queried frontier may render as a room-level semantic
  correction because the frontier represents a room entrance. The graph
  simulator used for numerical results keeps the stricter one-query-one-frontier
  abstraction.
- `make_3d_building_demo.py`: an interactive Three.js building visualizer using
  the same floor-plan adapter and Lagrangian-MPC trajectory. It renders walls,
  fog-of-war cells, smoke/risk regions, cloud-query beams, robot trails, and
  dog-like robot bodies in a 3D floor of the building. The visualizer supports
  deterministic replay through URL parameters such as `?frame=63&play=0`, so
  qualitative figures can be tied to exact trace frames.
- `make_3d_storyboard.py`: builds a four-panel qualitative result figure from
  captured 3D frames: cloud-coupled exploration, mid-episode fog opening, victim
  detection, and full-opening continuation.
