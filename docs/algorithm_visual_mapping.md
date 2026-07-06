# Algorithm-to-Visualization Mapping

This demo is generated from the same policy call used by the simulator:

```text
observed map + robot states + semantic frontiers
    -> GraphLagrangianMPCPolicy.decide(...)
    -> frame assignments, cloud queries, frontier prices
    -> 3D replay JSON
    -> Three.js building animation
```

The 3D scene is therefore a replay of the algorithm trace, not a hand-authored
animation.

## Implemented Algorithm Variables

At each MPC epoch, the policy solves two relaxed subproblems and updates the
frontier prices:

- `x_{r,f,t}`: robot-to-frontier assignment from the physical exploration
  subproblem.
- `z_{f,t}`: cloud large-model query decision from the cognition subproblem.
- `lambda_f`: Lagrangian frontier price for the coupling constraint
  `z_{f,t} <= sum_r x_{r,f,t}`.
- `cloud_value_f - lambda_f`: net score used by the cloud top-`K` selector.

The current implementation records these variables in
`GraphLagrangianMPCPolicy.last_debug`. The floor-plan adapter copies the debug
state into every frame, and `make_3d_building_demo.py` writes it into
`results/building_3d_trace.json` under `frames[i].algorithm`.

## Visual Correspondence

| Algorithm object | JSON field | 3D visual |
| --- | --- | --- |
| Revealed map state | `frames[i].observed` | Bright floor cells |
| Unknown cells | Complement of `observed` | Dark fog-of-war floor |
| Frontier set | `frames[i].abstractFrontiers` | Green or amber cylinders |
| Instruction-conditioned VLN relevance | `cellRelevance["x,y"]` | Green frontiers are high relevance; amber frontiers are low relevance |
| Robot assignment `x_{r,f,t}=1` | `frames[i].assignments` and `frames[i].algorithm.assignment` | Blue line from robot to selected frontier |
| Device-only local probe | `frames[i].algorithm.local_probes` | Blue line without a cyan cloud beam |
| Semantic region capacity | `frames[i].algorithm.frontiers["x,y"].region` | At most one robot is assigned to an ordinary room-level region in one MPC step |
| Cloud query `z_{f,t}=1` | `frames[i].cloudQueries` and `frames[i].algorithm.selected_queries` | Cyan vertical beam at queried frontier |
| Lagrangian price `lambda_f` | `frames[i].algorithm.frontiers["x,y"].price` | Shown in the algorithm trace panel |
| Net cloud score | `frames[i].algorithm.top_frontiers[*].net_cloud_value` | Shown in the algorithm trace panel |
| Risk belief | `frames[i].risky` | Smoke columns |
| Robot feedback after motion | Next frame's `observed`, beliefs, and frontiers | Newly revealed floor and changed frontier set |

The right-side "Algorithm trace" panel is designed as a reviewer check. For a
fixed URL such as `building_3d_demo.html?frame=45&play=0`, the panel reports the
exact `x`, `z`, `lambda`, and cloud-value quantities that produced the visible
robot paths and cloud beams in that frame.

## What This Does Not Claim

The 3D demo does not simulate full physics, locomotion control, or a trained
VLN model. It abstracts the VLN output into instruction-conditioned frontier
beliefs, then studies the OR scheduling problem: how cloud cognition should be
coupled with multi-robot fog-of-war exploration under delay, risk, and limited
cloud capacity.
