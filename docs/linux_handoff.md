# Linux Handoff: RescueBrain-FSR

This is the handoff note for continuing the project on Linux. The current
Windows workspace is a research prototype for cloud-device VLN scheduling in
emergency multi-robot search. The next phase should move from the current
HoloAgent-shaped simulator to a real HoloAgent/FSR-VLN backend.

## Current Research Direction

Working title:

```text
RescueBrain-FSR: Cloud-Assisted Multi-Robot VLN Scheduling for Emergency Search
```

Core idea:

```text
multiple quadruped robots explore an unknown building
        +
onboard small VLN gives fast but noisy local scores
        +
cloud FSR-VLN/HMSG gives delayed high-confidence room/object/pose results
        +
an MPC scheduler decides robot-region assignment and cloud query timing
```

For a five-page IEEE TVT letter, the clean story is a system and scheduling
paper, not a new VLN-model paper.

## What Is Already Implemented

- Graph-based numerical simulator:
  - `src/vln_or/graph_sim.py`
  - `GraphLagrangianMPCPolicy`
  - Lagrangian frontier prices;
  - robot assignment + cloud top-K decomposition;
  - delayed cloud result model;
  - baselines and result generation.
- Floor-plan and 3D emergency simulator:
  - `scripts/make_floorplan_demo.py`
  - `scripts/make_3d_building_demo.py`
  - `scripts/make_3d_storyboard.py`
- Current VLN-in-the-loop interface:
  - `VlnResult`
  - `SimulatedHMSGVLNService`
  - local tier: `onboard-clip`;
  - cloud tier: `fsr-vln-hmsg`;
  - outputs: `room`, `room_kind`, `object_label`, `target_pose`, `score`,
    `confidence`, `latency`.
- 3D replay panel:
  - robot assignment lines;
  - cloud query beams;
  - local VLN top score;
  - cloud FSR-VLN/HMSG return;
  - Lagrangian price and net cloud value.
- Paper draft:
  - `paper/main.tex`
  - currently more like a full research draft than a TVT short letter.

## Important Files

```text
README.md
docs/research_model.md
docs/system_architecture.md
docs/algorithm_visual_mapping.md
docs/linux_handoff.md

src/vln_or/graph_sim.py
scripts/make_floorplan_demo.py
scripts/make_3d_building_demo.py
scripts/run_graph_results.py

paper/main.tex
paper/references.bib
```

Do not rely on `external/HoloAgent` from the Windows machine. It was cloned only
for inspection and is now ignored by `.gitignore`. Clone HoloAgent freshly on
Linux.

## Linux Setup: RescueBrain Core

From a fresh Linux checkout:

```bash
cd VLN+OR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
export PYTHONPATH=src
```

Run tests:

```bash
python -m unittest discover -s tests
```

Generate graph results:

```bash
python scripts/run_graph_results.py \
  --episodes 80 \
  --latency-episodes 35 \
  --robots 3 \
  --rooms 16 \
  --horizon 80
```

Generate the 3D VLN-in-the-loop simulation:

```bash
python scripts/make_3d_building_demo.py \
  --seed 8 \
  --robots 3 \
  --horizon 120 \
  --max-frames 90 \
  --sensor-radius 5 \
  --instruction "Find an injured person near the medical room or lab while avoiding smoke."
```

View it:

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Open:

```text
http://127.0.0.1:8765/results/building_3d_demo.html?frame=18&play=0&theta=0.02&phi=0.92&radius=44
```

Frame 18 is useful because it shows both local VLN and a returned cloud
FSR-VLN/HMSG result in the right-side panel.

## Current Simulation Caveat

The current `SimulatedHMSGVLNService` is not the real HoloAgent model. It is a
drop-in backend that mimics HoloAgent/FSR-VLN output shape:

```text
query, backend, model_tier, room, room_kind, object_label,
target_pose, score, confidence, latency
```

This is useful for debugging the scheduler and visualization, but the next Linux
goal should be to replace the cloud tier with real HoloAgent/FSR-VLN queries.

## Linux Setup: HoloAgent / FSR-VLN

Recommended: Linux + CUDA + conda or Docker. Windows native is not recommended
for HoloAgent because of Open3D, Habitat, SAM, OpenCLIP, and CUDA dependencies.

Clone HoloAgent separately:

```bash
mkdir -p external
git clone https://github.com/HorizonRobotics/HoloAgent.git external/HoloAgent
cd external/HoloAgent/fsr_vln
```

Create the FSR-VLN env using their instructions:

```bash
conda env create -f environment.yaml
conda activate fsrvln
pip install -e .
```

Download checkpoints:

```bash
mkdir -p checkpoints
# OpenCLIP ViT-L/14 checkpoint, per HoloAgent README
# SAM checkpoint, per HoloAgent README
```

Download their RGB-D datasets from the HoloAgent/FSR-VLN README, or start with
their prebuilt graph if available.

Build an HMSG graph:

```bash
python application/semantic_scene_reconstrucion_offline/semantic_scene_reconstruction.py \
  --config-name=semantic_scene_reconstruction_ic4f
```

Query the graph:

```bash
python application/visualize_query_graph/visualize_query_graph_ic4f.py
```

## Real FSR-VLN Adapter Plan

Create:

```text
src/vln_or/holoagent_adapter.py
```

Target interface:

```python
class HoloAgentVLNService:
    def __init__(self, graph_path: str, config_path: str, use_gpt: bool = False):
        ...

    def cloud_query(self, instruction: str, top_k: int = 5) -> list[VlnResult]:
        floor, room, obj, res_dict = hmsg.query_hierarchy_protected(
            instruction,
            top_k=top_k,
            use_gpt=self.use_gpt,
        )
        ...
```

Map FSR-VLN outputs into `VlnResult`:

```text
room[i].name or room[i].room_id       -> room
object label or object id             -> object_label
obj[i].pcd.get_center()               -> target_pose
res_dict["object_scores"][i]          -> score
measured query runtime or queue delay  -> latency
backend                               -> fsr-vln-hmsg
model_tier                            -> cloud
```

Important: do not query the full HMSG as an oracle if the paper claims unknown
building exploration. For the publishable version, restrict the query context to
one of:

- currently observed HMSG nodes;
- frontier-adjacent rooms/views;
- a partial graph revealed by robot trajectories.

The simplest first paper version can say: robots build/reveal a partial HMSG
online, and cloud FSR-VLN only refines candidate regions already discovered by
frontiers.

## Suggested Next Milestones

1. **Smoke Test HoloAgent**
   - Run one FSR-VLN query on their sample scene.
   - Save a JSON result with room/object/score/pose/runtime.

2. **Write Adapter**
   - Implement `HoloAgentVLNService`.
   - Add a script `scripts/run_holoagent_query_smoke.py`.
   - Make it output `results/holoagent_query_smoke.json`.

3. **Replace Simulated Cloud**
   - Keep local tier simulated or lightweight CLIP.
   - Replace only cloud tier with real FSR-VLN query.
   - Feed query results into current `GraphLagrangianMPCPolicy` pipeline.

4. **Make a Real Scene Experiment**
   - One single-robot FSR-VLN navigation/search demo first.
   - Then three-robot scheduling on the same scene graph.

5. **TVT Letter**
   - Compress `paper/main.tex` to five pages.
   - Keep model simple.
   - Emphasize system + scheduling + traceable open-source VLN backend.

## Baselines for the Short Paper

Use these first:

- local-only VLN;
- cloud every K steps;
- cloud-only wait;
- uncertainty-only cloud query;
- RescueBrain-FSR.

Metrics:

- time-to-detection;
- success rate;
- explored area over time;
- cloud query count;
- duplicate room search count;
- average cloud latency;
- path length / SPL-like efficiency.

## Known Issues and Reviewer Risks

- If the full HMSG is queried globally, it is an oracle. Restrict query context.
- HoloAgent FSR-VLN is heavy; keep the RescueBrain environment separate from the
  HoloAgent conda environment.
- Current floor-plan simulator is publishable as a system visualization, but the
  main experiment should use a real HoloAgent/HMSG scene if time allows.
- Current `paper/main.tex` is longer than TVT letter format. It should be
  rewritten as a short letter after the real FSR-VLN smoke test is available.

## Current Verification Before Handoff

On Windows before handoff, the following passed:

```text
python -m unittest discover -s tests
```

The 3D demo was regenerated and browser-checked at:

```text
results/building_3d_demo.html?frame=18&play=0&theta=0.02&phi=0.92&radius=44
```

The page showed:

```text
local VLN top: onboard-clip
cloud FSR-VLN return: ...
```

