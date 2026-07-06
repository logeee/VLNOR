from __future__ import annotations

import base64
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


PANELS = [
    (
        "Cloud-coupled exploration, t=3",
        "building_3d_cloud_frame.png",
    ),
    (
        "Mid-episode fog opening, t=45",
        "building_3d_mid_frame.png",
    ),
    (
        "Victim detected, t=63",
        "building_3d_detection_frame.png",
    ),
    (
        "Full-opening continuation, t=137",
        "building_3d_full_open_frame.png",
    ),
]


def embed_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    panel_w, panel_h = 640, 360
    gap = 28
    margin = 34
    caption_h = 34
    width = margin * 2 + panel_w * 2 + gap
    height = margin * 2 + (panel_h + caption_h) * 2 + gap
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#111514"/>',
        '<text x="34" y="24" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="700" fill="#f4f7ef">RescueBrain 3D building simulation storyboard</text>',
    ]
    for idx, (caption, filename) in enumerate(PANELS):
        row, col = divmod(idx, 2)
        x = margin + col * (panel_w + gap)
        y = margin + 12 + row * (panel_h + caption_h + gap)
        href = embed_png(RESULTS / filename)
        parts.append(
            f'<image x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" href="{href}" preserveAspectRatio="xMidYMid slice"/>'
        )
        parts.append(
            f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#53615a" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{x}" y="{y + panel_h + 22}" font-family="Arial, Helvetica, sans-serif" font-size="15" fill="#eaf1eb">{caption}</text>'
        )
    parts.append("</svg>")
    out = RESULTS / "building_3d_storyboard.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
