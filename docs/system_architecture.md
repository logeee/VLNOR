# RescueBrain-FSR System Architecture

## System Goal

The system prototype should demonstrate a real VLN-in-the-loop emergency search
workflow rather than only a synthetic optimization simulator. The first target
is a reproducible simulation stack suitable for a five-page IEEE TVT letter.

## Layered Stack

```text
language instruction
        |
        v
cloud-device VLN service
  - local tier: fast onboard CLIP-style frontier scorer
  - cloud tier: FSR-VLN/HMSG query service
        |
        v
RescueBrain scheduler
  - robot-region assignment
  - cloud query top-K selection
  - device-only local probing
        |
        v
navigation/exploration simulator
  - fog-of-war map reveal
  - room-level semantic regions
  - risk/smoke fields
  - victim detection
        |
        v
3D replay and trace
```

## VLN Service Interface

The simulator now uses a HoloAgent-shaped `VlnResult` interface:

```text
query, backend, model_tier, room, room_kind, object_label,
target_pose, score, confidence, latency
```

The current backend is `simulated-hmsg`. It is intentionally shaped like
HoloAgent/FSR-VLN:

- local tier: `onboard-clip`, zero-latency, noisy room/frontier score;
- cloud tier: `fsr-vln-hmsg`, delayed, higher-confidence room/object/pose
  hypothesis.

To connect the real HoloAgent backend, replace the simulator cloud call with:

```python
floor, room, obj, res_dict = hmsg.query_hierarchy_protected(
    query_instruction,
    top_k=K,
    use_gpt=use_gpt,
)
```

Then map `room`, `obj[i].pcd.get_center()`, `res_dict["object_scores"]`, and the
measured runtime into `VlnResult`.

## Simulation Scene

The current scene is a multi-room emergency floor:

- rooms: offices, storage, lab, stairs, medical room, utility, exit;
- corridors and doors;
- smoke/risk cells;
- hidden victim in a medical/lab-relevant area;
- three quadruped robots starting from the entrance;
- natural-language task, e.g. `Find an injured person near the medical room or
  lab while avoiding smoke.`

Each frame records:

- robot positions, paths, trails, and assignments;
- revealed fog-of-war cells and frontiers;
- cloud query beams;
- local VLN top score;
- returned cloud FSR-VLN/HMSG room/object/pose hypothesis;
- Lagrangian prices and net cloud values.

## TVT Letter Positioning

The paper should not claim a new VLN foundation model. The contribution is a
system and scheduling layer:

1. Formulate emergency VLN search as cloud-device cooperative scheduling.
2. Use a real VLN-service interface: fast local scores and delayed cloud
   FSR-VLN/HMSG refinement.
3. Decompose the online problem into robot assignment and cloud query selection.
4. Demonstrate the system in a 3D fog-of-war emergency scene with traceable VLN
   calls.

