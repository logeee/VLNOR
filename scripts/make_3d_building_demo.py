from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from make_floorplan_demo import (  # noqa: E402
    Cell,
    FloorPlan,
    Frame,
    instruction_relevance,
    room_for_cell,
    simulate_floorplan,
)


THREE_VERSION = "0.160.0"
THREE_MODULE_URL = f"https://unpkg.com/three@{THREE_VERSION}/build/three.module.js"


def ensure_three_vendor(out_path: Path) -> None:
    vendor_dir = out_path.parent / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    target = vendor_dir / "three.module.js"
    if target.exists() and target.stat().st_size > 100_000:
        return
    with urllib.request.urlopen(THREE_MODULE_URL, timeout=30) as response:
        target.write_bytes(response.read())


def cell_list(cells: set[Cell] | list[Cell] | tuple[Cell, ...]) -> list[list[int]]:
    return [[x, y] for x, y in sorted(cells)]


def wall_segments(plan: FloorPlan) -> list[dict[str, float | str]]:
    segments: set[tuple[float, float, str]] = set()
    for x, y in plan.free:
        if (x - 1, y) not in plan.free:
            segments.add((float(x), y + 0.5, "vertical"))
        if (x + 1, y) not in plan.free:
            segments.add((float(x + 1), y + 0.5, "vertical"))
        if (x, y - 1) not in plan.free:
            segments.add((x + 0.5, float(y), "horizontal"))
        if (x, y + 1) not in plan.free:
            segments.add((x + 0.5, float(y + 1), "horizontal"))
    return [
        {"x": x, "y": y, "axis": axis}
        for x, y, axis in sorted(segments, key=lambda item: (item[2], item[1], item[0]))
    ]


def frame_payload(frame: Frame) -> dict[str, object]:
    return {
        "time": frame.time,
        "observed": cell_list(frame.observed),
        "frontiers": cell_list(frame.frontiers),
        "abstractFrontiers": cell_list(frame.abstract_frontiers),
        "assignments": {
            robot_id: [cell[0], cell[1]]
            for robot_id, cell in sorted(frame.assignments.items())
        },
        "cloudQueries": cell_list(frame.cloud_queries),
        "waiting": sorted(frame.waiting),
        "detected": frame.detected,
        "algorithm": frame.algorithm or {},
        "robots": [
            {
                "id": robot.robot_id,
                "position": [robot.position[0], robot.position[1]],
                "target": (
                    [robot.target[0], robot.target[1]]
                    if robot.target is not None
                    else None
                ),
                "path": cell_list(robot.path or []),
            }
            for robot in frame.robots
        ],
        "trails": {
            robot_id: cell_list(path)
            for robot_id, path in sorted(frame.trails.items())
        },
    }


def plan_payload(plan: FloorPlan, frames: list[Frame]) -> dict[str, object]:
    cell_kinds = {}
    cell_relevance = {}
    for cell in plan.free:
        room = room_for_cell(plan, cell)
        cell_kinds[f"{cell[0]},{cell[1]}"] = room.kind if room else "corridor"
        cell_relevance[f"{cell[0]},{cell[1]}"] = round(instruction_relevance(plan, cell), 4)
    return {
        "width": plan.width,
        "height": plan.height,
        "instruction": plan.instruction.text,
        "free": cell_list(plan.free),
        "risky": cell_list(plan.risky),
        "victim": [plan.victim[0], plan.victim[1]],
        "start": [plan.start[0], plan.start[1]],
        "cellKinds": cell_kinds,
        "cellRelevance": cell_relevance,
        "rooms": [
            {
                "name": room.name,
                "kind": room.kind,
                "rect": {
                    "x": room.rect.x,
                    "y": room.rect.y,
                    "w": room.rect.w,
                    "h": room.rect.h,
                },
                "doors": cell_list(room.doors),
            }
            for room in plan.rooms
        ],
        "walls": wall_segments(plan),
        "frames": [frame_payload(frame) for frame in frames],
    }


def html_document(data: dict[str, object]) -> str:
    data_json = json.dumps(data, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RescueBrain 3D Building Demo</title>
  <style>
    html, body {{
      margin: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #141716;
      color: #eef3ef;
      font-family: Arial, Helvetica, sans-serif;
    }}
    #app {{
      position: fixed;
      inset: 0;
    }}
    #hud {{
      position: fixed;
      top: 16px;
      left: 18px;
      width: min(520px, calc(100vw - 36px));
      color: #f3f7f4;
      text-shadow: 0 2px 8px rgba(0, 0, 0, 0.7);
      pointer-events: none;
      box-sizing: border-box;
      z-index: 4;
    }}
    #title {{
      font-size: 19px;
      font-weight: 700;
      letter-spacing: 0;
      margin-bottom: 6px;
    }}
    #metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 14px;
      font-size: 13px;
      line-height: 1.35;
    }}
    #instruction {{
      margin-top: 6px;
      font-size: 12px;
      line-height: 1.35;
      color: #dbe6dc;
      overflow-wrap: anywhere;
    }}
    #algorithm {{
      position: fixed;
      top: 16px;
      right: 18px;
      width: min(430px, calc(100vw - 36px));
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 5px;
      padding: 10px 12px;
      border: 1px solid rgba(212, 231, 219, 0.28);
      background: rgba(6, 12, 11, 0.74);
      backdrop-filter: blur(7px);
      font-size: 12px;
      line-height: 1.3;
      color: #d7e9df;
      text-shadow: none;
      pointer-events: none;
      box-sizing: border-box;
      z-index: 8;
    }}
    #algorithm span {{
      white-space: normal;
      overflow-wrap: anywhere;
    }}
    #algorithm .panel-title {{
      color: #f3f7f4;
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 2px;
    }}
    #controls {{
      position: fixed;
      left: 50%;
      bottom: 18px;
      transform: translateX(-50%);
      display: flex;
      gap: 8px;
      align-items: center;
      width: min(620px, calc(100vw - 32px));
      justify-content: center;
      box-sizing: border-box;
    }}
    button {{
      width: 42px;
      height: 42px;
      border: 1px solid rgba(255, 255, 255, 0.24);
      border-radius: 50%;
      background: rgba(18, 26, 24, 0.72);
      color: #f3f7f4;
      font-weight: 700;
      cursor: pointer;
      backdrop-filter: blur(8px);
    }}
    #scrubber {{
      flex: 1 1 auto;
      min-width: 80px;
      max-width: 460px;
      accent-color: #38b2ac;
    }}
    canvas {{
      display: block;
    }}
    @media (max-width: 900px) {{
      #hud {{
        width: calc(100vw - 36px);
      }}
      #metrics {{
        font-size: 12px;
        gap: 5px 9px;
      }}
      #instruction {{
        display: none;
      }}
      #algorithm {{
        display: none;
      }}
    }}
    @media (max-width: 560px) {{
      #controls {{
        width: calc(100vw - 44px);
        bottom: 14px;
      }}
      button {{
        width: 40px;
        height: 40px;
      }}
    }}
  </style>
</head>
<body>
  <div id="app"></div>
  <div id="hud">
    <div id="title">RescueBrain 3D building simulation</div>
    <div id="metrics"></div>
    <div id="instruction"></div>
  </div>
  <div id="algorithm"></div>
  <div id="controls">
    <button id="prev" aria-label="Previous frame">&lt;</button>
    <button id="toggle" aria-label="Play or pause">||</button>
    <button id="next" aria-label="Next frame">&gt;</button>
    <input id="scrubber" aria-label="Timeline" type="range" min="0" value="0">
  </div>
  <script>
    window.__demoErrors = [];
    window.addEventListener('error', (event) => {{
      window.__demoErrors.push(event.message || String(event.error || event.type));
    }});
    window.addEventListener('unhandledrejection', (event) => {{
      window.__demoErrors.push(String(event.reason || event.type));
    }});
  </script>
  <script type="module">
    import * as THREE from './vendor/three.module.js';

    const DATA = {data_json};
    const CELL = 1.0;
    const params = new URLSearchParams(window.location.search);
    const requestedFrame = Number(params.get('frame') || '0');
    const requestedPlay = params.get('play') !== '0' && params.get('pause') !== '1';
    const app = document.getElementById('app');
    const metrics = document.getElementById('metrics');
    const instruction = document.getElementById('instruction');
    const algorithm = document.getElementById('algorithm');
    const scrubber = document.getElementById('scrubber');
    const toggle = document.getElementById('toggle');

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x141716);
    scene.fog = new THREE.Fog(0x141716, 34, 78);

    const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 160);
    camera.position.set(0, 25, 36);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    app.appendChild(renderer.domElement);

    let orbitTheta = Number(params.get('theta') || '0.02');
    let orbitPhi = Number(params.get('phi') || '0.92');
    let orbitRadius = Number(params.get('radius') || '44');
    const orbitTarget = new THREE.Vector3(0, 0.25, 0);
    function updateCamera() {{
      camera.position.set(
        orbitRadius * Math.sin(orbitPhi) * Math.sin(orbitTheta),
        orbitRadius * Math.cos(orbitPhi),
        orbitRadius * Math.sin(orbitPhi) * Math.cos(orbitTheta)
      );
      camera.lookAt(orbitTarget);
    }}
    updateCamera();
    let dragging = false;
    let lastPointer = null;
    renderer.domElement.addEventListener('pointerdown', (event) => {{
      dragging = true;
      lastPointer = [event.clientX, event.clientY];
      renderer.domElement.setPointerCapture(event.pointerId);
    }});
    renderer.domElement.addEventListener('pointerup', () => {{
      dragging = false;
      lastPointer = null;
    }});
    renderer.domElement.addEventListener('pointermove', (event) => {{
      if (!dragging || !lastPointer) return;
      const dx = event.clientX - lastPointer[0];
      const dy = event.clientY - lastPointer[1];
      orbitTheta -= dx * 0.005;
      orbitPhi = Math.max(0.38, Math.min(1.34, orbitPhi + dy * 0.004));
      lastPointer = [event.clientX, event.clientY];
      updateCamera();
    }});
    renderer.domElement.addEventListener('wheel', (event) => {{
      orbitRadius = Math.max(24, Math.min(68, orbitRadius + event.deltaY * 0.018));
      updateCamera();
    }}, {{ passive: true }});

    scene.add(new THREE.HemisphereLight(0xe8fff5, 0x243028, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2.4);
    sun.position.set(-16, 24, 18);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    scene.add(sun);

    const materials = {{
      corridor: new THREE.MeshStandardMaterial({{ color: 0xf1efe7, roughness: 0.82 }}),
      office: new THREE.MeshStandardMaterial({{ color: 0xeeddbf, roughness: 0.82 }}),
      storage: new THREE.MeshStandardMaterial({{ color: 0xd9d0be, roughness: 0.86 }}),
      lab: new THREE.MeshStandardMaterial({{ color: 0xcfddeb, roughness: 0.78 }}),
      stairs: new THREE.MeshStandardMaterial({{ color: 0xded4ee, roughness: 0.8 }}),
      medical: new THREE.MeshStandardMaterial({{ color: 0xebcfd0, roughness: 0.76 }}),
      utility: new THREE.MeshStandardMaterial({{ color: 0xded5ca, roughness: 0.82 }}),
      exit: new THREE.MeshStandardMaterial({{ color: 0xd6e8cf, roughness: 0.8 }}),
      wall: new THREE.MeshStandardMaterial({{ color: 0x6f756c, roughness: 0.74 }}),
      fog: new THREE.MeshStandardMaterial({{ color: 0x050708, transparent: true, opacity: 0.88, roughness: 1.0 }}),
      frontier: new THREE.MeshStandardMaterial({{ color: 0xff9a2f, emissive: 0x5b2700, emissiveIntensity: 0.4 }}),
      semantic: new THREE.MeshStandardMaterial({{ color: 0x48bb78, emissive: 0x133b25, emissiveIntensity: 0.55 }}),
      cloud: new THREE.MeshStandardMaterial({{ color: 0x38b2ac, emissive: 0x0b3b38, emissiveIntensity: 0.8, transparent: true, opacity: 0.72 }}),
      risk: new THREE.MeshStandardMaterial({{ color: 0xdb5f22, emissive: 0x5e1706, emissiveIntensity: 0.4, transparent: true, opacity: 0.42 }}),
      victim: new THREE.MeshStandardMaterial({{ color: 0xd92d20, emissive: 0x6b1009, emissiveIntensity: 0.6 }}),
      lowSemantic: new THREE.MeshStandardMaterial({{ color: 0xf59e0b, emissive: 0x3f2202, emissiveIntensity: 0.35 }}),
      path: new THREE.LineBasicMaterial({{ color: 0xf5f5f0, transparent: true, opacity: 0.44 }}),
      assignment: new THREE.LineBasicMaterial({{ color: 0x7dd3fc, transparent: true, opacity: 0.74 }}),
    }};

    const robotPalette = [0x2f7de1, 0x43a047, 0x9b5de5, 0xc76d24];
    const tileMeshes = new Map();
    const fogMeshes = new Map();
    const riskMeshes = new Map();
    const robotGroups = new Map();
    const dynamicGroup = new THREE.Group();
    const trailGroup = new THREE.Group();
    const assignmentGroup = new THREE.Group();
    const labelGroup = new THREE.Group();
    scene.add(dynamicGroup, trailGroup, assignmentGroup, labelGroup);

    function key(cell) {{
      return `${{cell[0]}},${{cell[1]}}`;
    }}

    function world(cell, y = 0) {{
      return new THREE.Vector3(
        (cell[0] - DATA.width / 2 + 0.5) * CELL,
        y,
        (cell[1] - DATA.height / 2 + 0.5) * CELL
      );
    }}

    function boundaryWorld(x, z, y = 0) {{
      return new THREE.Vector3(
        (x - DATA.width / 2) * CELL,
        y,
        (z - DATA.height / 2) * CELL
      );
    }}

    const floorGeometry = new THREE.BoxGeometry(0.98, 0.06, 0.98);
    const fogGeometry = new THREE.BoxGeometry(0.98, 0.88, 0.98);
    DATA.free.forEach((cell) => {{
      const kind = DATA.cellKinds[key(cell)] || 'corridor';
      const tile = new THREE.Mesh(floorGeometry, materials[kind] || materials.corridor);
      tile.position.copy(world(cell, -0.03));
      tile.receiveShadow = true;
      scene.add(tile);
      tileMeshes.set(key(cell), tile);

      const fog = new THREE.Mesh(fogGeometry, materials.fog);
      fog.position.copy(world(cell, 0.44));
      scene.add(fog);
      fogMeshes.set(key(cell), fog);
    }});

    DATA.walls.forEach((segment) => {{
      const geom = segment.axis === 'vertical'
        ? new THREE.BoxGeometry(0.12, 1.58, 1.02)
        : new THREE.BoxGeometry(1.02, 1.58, 0.12);
      const wall = new THREE.Mesh(geom, materials.wall);
      wall.position.copy(boundaryWorld(segment.x, segment.y, 0.79));
      wall.castShadow = true;
      wall.receiveShadow = true;
      scene.add(wall);
    }});

    const riskGeometry = new THREE.CylinderGeometry(0.38, 0.48, 1.25, 14, 1, true);
    DATA.risky.forEach((cell) => {{
      const risk = new THREE.Mesh(riskGeometry, materials.risk);
      risk.position.copy(world(cell, 0.66));
      risk.visible = false;
      scene.add(risk);
      riskMeshes.set(key(cell), risk);
    }});

    function createRobot(color) {{
      const group = new THREE.Group();
      const bodyMat = new THREE.MeshStandardMaterial({{ color, roughness: 0.54, metalness: 0.08 }});
      const darkMat = new THREE.MeshStandardMaterial({{ color: 0x101616, roughness: 0.72 }});
      const body = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.28, 0.38), bodyMat);
      body.position.y = 0.42;
      const head = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.18, 0.24), bodyMat);
      head.position.set(0.38, 0.46, 0);
      group.add(body, head);
      for (const sx of [-0.22, 0.22]) {{
        for (const sz of [-0.14, 0.14]) {{
          const leg = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.34, 0.08), darkMat);
          leg.position.set(sx, 0.2, sz);
          group.add(leg);
        }}
      }}
      const sensor = new THREE.Mesh(
        new THREE.ConeGeometry(0.26, 0.52, 18, 1, true),
        new THREE.MeshStandardMaterial({{ color: 0x8bd7ff, transparent: true, opacity: 0.22, emissive: 0x123c56 }})
      );
      sensor.rotation.z = -Math.PI / 2;
      sensor.position.set(0.66, 0.44, 0);
      group.add(sensor);
      return group;
    }}

    function clearGroup(group) {{
      while (group.children.length) {{
        const child = group.children.pop();
        if (child.geometry) child.geometry.dispose();
        group.remove(child);
      }}
    }}

    function addLine(group, cells, material, y = 0.1) {{
      if (!cells || cells.length < 2) return;
      const points = cells.map((cell) => world(cell, y));
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      group.add(new THREE.Line(geometry, material));
    }}

    function addMarker(cell, material, radius, height) {{
      const marker = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, height, 24), material);
      marker.position.copy(world(cell, height / 2 + 0.08));
      dynamicGroup.add(marker);
    }}

    function makeLabel(text) {{
      const canvas = document.createElement('canvas');
      canvas.width = 256;
      canvas.height = 72;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.font = '700 30px Arial';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(9, 14, 13, 0.62)';
      ctx.fillRect(8, 10, 240, 52);
      ctx.strokeStyle = 'rgba(255,255,255,0.48)';
      ctx.strokeRect(8, 10, 240, 52);
      ctx.fillStyle = '#f4f7ef';
      ctx.fillText(text, 128, 37);
      const texture = new THREE.CanvasTexture(canvas);
      const material = new THREE.SpriteMaterial({{ map: texture, transparent: true }});
      const sprite = new THREE.Sprite(material);
      sprite.scale.set(3.1, 0.86, 1);
      return sprite;
    }}

    DATA.rooms.forEach((room) => {{
      const label = makeLabel(room.name);
      label.position.set(
        (room.rect.x + room.rect.w / 2 - DATA.width / 2) * CELL,
        1.9,
        (room.rect.y + room.rect.h / 2 - DATA.height / 2) * CELL
      );
      label.userData.room = room;
      label.visible = false;
      labelGroup.add(label);
    }});

    function applyFrame(index) {{
      const frame = DATA.frames[index];
      const observed = new Set(frame.observed.map(key));
      const frontiers = new Set(frame.frontiers.map(key));
      const semanticFrontiers = new Set(frame.abstractFrontiers.map(key));
      const clouds = new Set(frame.cloudQueries.map(key));
      const debug = frame.algorithm || {{}};

      fogMeshes.forEach((mesh, cellKey) => {{
        mesh.visible = !observed.has(cellKey);
      }});
      riskMeshes.forEach((mesh, cellKey) => {{
        mesh.visible = observed.has(cellKey);
      }});

      clearGroup(dynamicGroup);
      clearGroup(trailGroup);
      clearGroup(assignmentGroup);

      frame.frontiers.forEach((cell) => addMarker(cell, materials.frontier, 0.17, 0.08));
      frame.abstractFrontiers.forEach((cell) => {{
        const relevance = DATA.cellRelevance[key(cell)] || 0;
        addMarker(cell, relevance >= 0.62 ? materials.semantic : materials.lowSemantic, 0.22, 0.12);
      }});
      frame.cloudQueries.forEach((cell) => {{
        addMarker(cell, materials.cloud, 0.34, 0.18);
        const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.18, 2.2, 20, 1, true), materials.cloud);
        beam.position.copy(world(cell, 1.25));
        dynamicGroup.add(beam);
      }});
      if (frame.detected || observed.has(key(DATA.victim))) {{
        const victim = new THREE.Mesh(new THREE.SphereGeometry(0.28, 24, 16), materials.victim);
        victim.position.copy(world(DATA.victim, 0.38));
        dynamicGroup.add(victim);
      }}

      frame.robots.forEach((robot, idx) => {{
        if (!robotGroups.has(robot.id)) {{
          const group = createRobot(robotPalette[idx % robotPalette.length]);
          robotGroups.set(robot.id, group);
          scene.add(group);
        }}
        const group = robotGroups.get(robot.id);
        group.position.copy(world(robot.position, 0));
        group.scale.setScalar(frame.waiting.includes(robot.id) ? 0.95 : 1.0);
        const target = frame.assignments[robot.id];
        if (target) {{
          const dx = target[0] - robot.position[0];
          const dz = target[1] - robot.position[1];
          group.rotation.y = Math.atan2(dx, dz);
          addLine(assignmentGroup, [robot.position, target], materials.assignment, 0.18);
        }}
        addLine(trailGroup, frame.trails[robot.id], new THREE.LineBasicMaterial({{ color: robotPalette[idx % robotPalette.length], transparent: true, opacity: 0.62 }}), 0.12);
      }});

      labelGroup.children.forEach((label) => {{
        const room = label.userData.room;
        let observedCells = 0;
        const totalCells = Math.max(1, room.rect.w * room.rect.h);
        for (let x = room.rect.x; x < room.rect.x + room.rect.w; x += 1) {{
          for (let y = room.rect.y; y < room.rect.y + room.rect.h; y += 1) {{
            if (observed.has(`${{x}},${{y}}`)) observedCells += 1;
          }}
        }}
        label.visible = observedCells / totalCells > 0.22;
      }});

      const observedRatio = Math.round((observed.size / DATA.free.length) * 1000) / 10;
      metrics.innerHTML = [
        `<span>t=${{frame.time}}</span>`,
        `<span>observed=${{observedRatio}}%</span>`,
        `<span>frontiers=${{frontiers.size}}</span>`,
        `<span>cloud=${{clouds.size}}</span>`,
        `<span>victim=${{frame.detected ? 'detected' : 'hidden'}}</span>`
      ].join('');
      instruction.textContent = DATA.instruction;
      const top = debug.top_frontiers && debug.top_frontiers.length ? debug.top_frontiers[0] : null;
      const assigned = debug.assignment ? Object.entries(debug.assignment)
        .filter(([, cell]) => Array.isArray(cell))
        .map(([robot, cell]) => `${{robot}}->(${{cell[0]}},${{cell[1]}})`)
        .join('  ') : '';
      const selected = debug.selected_queries && debug.selected_queries.length
        ? debug.selected_queries.map((cell) => `(${{cell[0]}},${{cell[1]}})`).join(' ')
        : 'none';
      const localProbes = debug.local_probes ? Object.entries(debug.local_probes)
        .filter(([, cell]) => Array.isArray(cell))
        .map(([robot, cell]) => `${{robot}}->(${{cell[0]}},${{cell[1]}})`)
        .join('  ') : '';
      const cloudReturn = debug.vln && debug.vln.cloud_returns && debug.vln.cloud_returns.length
        ? debug.vln.cloud_returns[debug.vln.cloud_returns.length - 1].result
        : null;
      const localTop = top && top.local_vln ? top.local_vln : null;
      algorithm.innerHTML = [
        `<span class="panel-title">Algorithm trace</span>`,
        `<span>policy: ${{debug.policy || 'n/a'}}; dual iters: ${{debug.iterations || 0}}; cloud cap: ${{debug.cloud_capacity || 0}}</span>`,
        `<span>x assignment lines: ${{assigned || 'none'}}</span>`,
        `<span>device local probes: ${{localProbes || 'none'}}</span>`,
        `<span>z cloud beams: ${{selected}}</span>`,
        localTop ? `<span>local VLN top: ${{localTop.backend}}, score=${{Number(localTop.score).toFixed(2)}}, conf=${{Number(localTop.confidence).toFixed(2)}}</span>` : '<span>local VLN top: n/a</span>',
        cloudReturn ? `<span>cloud FSR-VLN return: ${{cloudReturn.room}}/${{cloudReturn.object}}, score=${{Number(cloudReturn.score).toFixed(2)}}, latency=${{cloudReturn.latency}}</span>` : '<span>cloud FSR-VLN return: pending/none</span>',
        top ? `<span>lambda/value top: (${{top.cell[0]}},${{top.cell[1]}}), region=${{top.region || 'cell'}}, net=${{Number(top.net_cloud_value).toFixed(2)}}, lambda=${{Number(top.price).toFixed(2)}}, value=${{Number(top.cloud_value).toFixed(2)}}</span>` : '<span>lambda/value top: n/a</span>',
        `<span>region capacity: at most one robot per room-level region in one MPC step.</span>`,
        `<span>VLN relevance: green high, amber low; black floor cells are still unknown.</span>`,
      ].join('');
      scrubber.value = String(index);
    }}

    let frameIndex = Math.max(0, Math.min(DATA.frames.length - 1, Number.isFinite(requestedFrame) ? requestedFrame : 0));
    let playing = requestedPlay;
    let lastAdvance = 0;
    scrubber.max = String(DATA.frames.length - 1);
    toggle.textContent = playing ? '||' : '>';
    applyFrame(frameIndex);

    document.getElementById('prev').addEventListener('click', () => {{
      frameIndex = (frameIndex - 1 + DATA.frames.length) % DATA.frames.length;
      applyFrame(frameIndex);
    }});
    document.getElementById('next').addEventListener('click', () => {{
      frameIndex = (frameIndex + 1) % DATA.frames.length;
      applyFrame(frameIndex);
    }});
    toggle.addEventListener('click', () => {{
      playing = !playing;
      toggle.textContent = playing ? '||' : '>';
    }});
    scrubber.addEventListener('input', () => {{
      frameIndex = Number(scrubber.value);
      applyFrame(frameIndex);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    function animate(time) {{
      requestAnimationFrame(animate);
      if (playing && time - lastAdvance > 720) {{
        lastAdvance = time;
        frameIndex = (frameIndex + 1) % DATA.frames.length;
        applyFrame(frameIndex);
      }}
      renderer.render(scene, camera);
    }}
    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a Three.js 3D building fog-of-war demo.")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument(
        "--instruction",
        default="Find an injured person near the medical room or lab while avoiding smoke.",
    )
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--max-frames", type=int, default=90)
    parser.add_argument("--sensor-radius", type=int, default=5)
    parser.add_argument("--full-open", action="store_true")
    parser.add_argument("--coverage-target", type=float, default=0.98)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "building_3d_demo.html")
    parser.add_argument("--trace-out", type=Path, default=ROOT / "results" / "building_3d_trace.json")
    args = parser.parse_args()

    plan, frames = simulate_floorplan(
        seed=args.seed,
        instruction_text=args.instruction,
        robots_count=args.robots,
        horizon=args.horizon,
        max_frames=args.max_frames,
        sensor_radius=args.sensor_radius,
        full_open=args.full_open,
        coverage_target=args.coverage_target,
    )
    data = plan_payload(plan, frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ensure_three_vendor(args.out)
    args.out.write_text(html_document(data), encoding="utf-8")
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
