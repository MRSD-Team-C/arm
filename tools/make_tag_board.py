"""Printable calibration board: two tag36h11 markers and contact circles on
the grid of so101/apriltag_grid.py, with a JSON description for the
calibration scripts. With --target, the target board real.rod_servo works on.

Layout (A4 landscape, mm, reference tag frame = grid frame):
  ref tag (id 0) centered at (0, 0), aux tag (id 1) at (130, 0): 40 mm black
  squares 90 mm apart at their inner edges
  circles: 20 mm across, at (i * 60, j * 60) wherever they clear a tag and its
  white quiet zone; each has a 10 mm inner ring (the rod's face) and a cross
  +X to the right, +Y up the page, +Z out of the paper

Target board (--target, calibration/target_board.pdf + .json): the same tags,
tag spacing, grid and 10 mm face rings, the tags on the page's top row and
nothing beside or above them; below them two rows of 5 circles, (i, j) for
i = -1..3, j = -1, -2, each 40 mm across (10 mm larger in radius).

Print at 100 % ("actual size"), then check the 100 mm scale bar and the tags'
40 mm with a ruler. If the print came out scaled, describe the board as
printed instead: --measured-tag-mm sets the tags' black square, and
--measured-bar-mm scales the layout (tag centers, circles). This rewrites only
the JSON, which the calibration scripts read; the PDF stays as designed.
(A4 landscape printed "fit to page" on US Letter comes out at 0.9407.)

    conda activate lerobot
    python -m tools.make_tag_board        # calibration/tag_board.pdf + .json
    python -m tools.make_tag_board --measured-tag-mm 37 --measured-bar-mm 94
    python -m tools.make_tag_board --target [--measured-tag-mm ...]   # calibration/target_board.*
"""

import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "tag_board")
TARGET_OUT = os.path.join(ROOT, "calibration", "target_board")

DPI = 600
PAGE_MM = (297.0, 210.0)
TAG_MM = 40.0
TAG_IDS = (0, 1)
AUX_X_MM = 130.0          # tag centers: 40 mm squares, 90 mm between inner edges
SPACING_MM = 60.0
CIRCLE_MM = 20.0
FACE_MM = 10.0            # the rod's flat top face
QUIET_MM = TAG_MM / 8     # one module of white around each tag
EDGE_MM = 8.0             # printer margin
REF_ON_PAGE_MM = (-AUX_X_MM / 2, 0.0)  # ref tag center relative to the page center

# Board layouts: output, circle size, the ref tag's place on the page, and the grid
# points tried (circles that would overlap a tag or the page edge are left out).
CALIBRATION = dict(out=OUT, circle_mm=CIRCLE_MM, ref_on_page_mm=REF_ON_PAGE_MM,
                   cols=range(-3, 6), rows=range(-3, 4), count=None, label_below=False)
# Tags 35 mm from the top edge (quiet zone and label clear of the 8 mm margin), the
# two circle rows below them centered left to right; the outer circles come within
# 8.5 mm of the side edges, so each label goes under its circle.
TARGET = dict(out=TARGET_OUT, circle_mm=40.0, ref_on_page_mm=(-60.0, PAGE_MM[1] / 2 - 35.0),
              cols=range(-1, 4), rows=(-1, -2), count=10, label_below=True)


def px(mm):
    return mm * DPI / 25.4


def to_page(x, y, layout=CALIBRATION):
    """Grid-frame mm -> page pixels (y down)."""
    ref = layout["ref_on_page_mm"]
    cx = PAGE_MM[0] / 2 + ref[0] + x
    cy = PAGE_MM[1] / 2 - (ref[1] + y)
    return px(cx), px(cy)


def circles(layout=CALIBRATION):
    tags = [(0.0, 0.0), (AUX_X_MM, 0.0)]
    d, ref = layout["circle_mm"], layout["ref_on_page_mm"]
    keep = TAG_MM / 2 + QUIET_MM + d / 2
    out = []
    for j in layout["rows"]:
        for i in layout["cols"]:
            x, y = i * SPACING_MM, j * SPACING_MM
            if any(abs(x - tx) < keep and abs(y - ty) < keep for tx, ty in tags):
                continue
            u, v = PAGE_MM[0] / 2 + ref[0] + x, PAGE_MM[1] / 2 + ref[1] + y
            r = d / 2
            if r + EDGE_MM <= u <= PAGE_MM[0] - r - EDGE_MM and r + EDGE_MM <= v <= PAGE_MM[1] - r - EDGE_MM:
                out.append((i, j, x, y))
    if layout["count"] is not None and len(out) != layout["count"]:
        raise SystemExit(f"layout gives {len(out)} circles, expected {layout['count']}")
    return out


def board_json(pts, tag_mm=None, bar_mm=None, circle_mm=CIRCLE_MM):
    """The board as printed: design sizes, or the measured tag side and layout scale."""
    tag_scale = 1.0 if tag_mm is None else tag_mm / TAG_MM
    layout = 1.0 if bar_mm is None else bar_mm / 100.0
    if tag_mm is not None and bar_mm is None:
        layout = tag_scale
    board = {
        "frame": "reference tag: origin at its center, +X toward the aux tag, +Y up the page, +Z out of the paper",
        "tag_family": "tag36h11",
        "tag_size_m": TAG_MM * tag_scale / 1000,
        "ref_id": TAG_IDS[0],
        "aux_id": TAG_IDS[1],
        "aux_in_ref_m": [AUX_X_MM * layout / 1000, 0.0, 0.0],
        "spacing_m": SPACING_MM * layout / 1000,
        "circle_diameter_m": circle_mm * layout / 1000,
        "circles": [{"i": i, "j": j, "xyz_m": [x * layout / 1000, y * layout / 1000, 0.0]} for i, j, x, y in pts],
    }
    if tag_mm is not None or bar_mm is not None:
        board["print"] = {
            "note": "sizes above are as printed: tag_size_m from the measured tag, the layout scaled by the bar",
            "design_tag_mm": TAG_MM, "measured_tag_mm": tag_mm,
            "design_bar_mm": 100.0, "measured_bar_mm": bar_mm,
            "tag_scale": tag_scale, "layout_scale": layout,
        }
    return board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured-tag-mm", type=float, help="black square side as printed (JSON only)")
    ap.add_argument("--measured-bar-mm", type=float, help="the 100 mm scale bar as printed (JSON only)")
    ap.add_argument("--target", action="store_true",
                    help="the target board for real.rod_servo (calibration/target_board.*) instead")
    args = ap.parse_args()
    lay = TARGET if args.target else CALIBRATION
    out_path = lay["out"]
    tag_mm, bar_mm = args.measured_tag_mm, args.measured_bar_mm
    if tag_mm is not None or bar_mm is not None:
        board = board_json(circles(lay), tag_mm, bar_mm, lay["circle_mm"])
        pr = board["print"]
        print(f"as printed: tag {board['tag_size_m'] * 1e3:.2f} mm (scale {pr['tag_scale']:.4f}), "
              f"layout scale {pr['layout_scale']:.4f} -> tag centers {board['aux_in_ref_m'][0] * 1e3:.1f} mm apart, "
              f"circle grid {board['spacing_m'] * 1e3:.1f} mm")
        if abs(pr["tag_scale"] / pr["layout_scale"] - 1) > 0.005:
            print(f"WARNING: tag scale and layout scale differ by {(pr['tag_scale'] / pr['layout_scale'] - 1) * 100:+.1f} %. "
                  f"A printer scales uniformly, so one measurement is probably off; the tag-to-tag center "
                  f"distance (longer, easier to measure) should read {AUX_X_MM * pr['layout_scale']:.1f} mm.")
        with open(out_path + ".json", "w") as f:
            json.dump(board, f, indent=2)
        print(f"wrote {out_path}.json (PDF unchanged)")
        return

    img = Image.new("L", (round(px(PAGE_MM[0])), round(px(PAGE_MM[1]))), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=round(px(3.0)))
    line = round(px(0.3))
    thin = max(1, round(px(0.15)))

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag_id, (tx, ty) in zip(TAG_IDS, [(0.0, 0.0), (AUX_X_MM, 0.0)]):
        side = round(px(TAG_MM))
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 8, borderBits=1)
        marker = cv2.resize(marker, (side, side), interpolation=cv2.INTER_NEAREST)
        cx, cy = to_page(tx, ty, lay)
        img.paste(Image.fromarray(marker), (round(cx - side / 2), round(cy - side / 2)))
        label = f"id {tag_id} ({'ref' if tag_id == TAG_IDS[0] else 'aux'}), {TAG_MM:.0f} mm"
        draw.text((cx, cy + px(TAG_MM / 2 + QUIET_MM + 1)), label, fill=0, font=font, anchor="mt")

    pts = circles(lay)
    circle_mm = lay["circle_mm"]
    for i, j, x, y in pts:
        cx, cy = to_page(x, y, lay)
        for d, w in ((circle_mm, line), (FACE_MM, thin)):
            r = px(d / 2)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=0, width=w)
        arm = px(circle_mm / 2 + 2)
        draw.line((cx - arm, cy, cx + arm, cy), fill=0, width=thin)
        draw.line((cx, cy - arm, cx, cy + arm), fill=0, width=thin)
        if lay["label_below"]:
            draw.text((cx, cy + px(circle_mm / 2 + 2.5)), f"{i},{j}", fill=0, font=font, anchor="mt")
        else:
            draw.text((cx + px(circle_mm / 2 + 1), cy + px(circle_mm / 2 + 1)), f"{i},{j}", fill=0, font=font,
                      anchor="lt")

    # 100 mm scale bar along the bottom edge, 10 mm ticks
    x0, y0 = px(EDGE_MM + 4), px(PAGE_MM[1] - EDGE_MM - 2)
    draw.line((x0, y0, x0 + px(100), y0), fill=0, width=line)
    for k in range(11):
        h = px(3 if k % 5 else 5)
        draw.line((x0 + px(10 * k), y0, x0 + px(10 * k), y0 - h), fill=0, width=thin)
    draw.text((x0 + px(104), y0), "100 mm -- print at 100 %, check this bar and the 40 mm tags",
              fill=0, font=font, anchor="ls")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path + ".pdf", resolution=DPI)
    board = board_json(pts, circle_mm=circle_mm)
    with open(out_path + ".json", "w") as f:
        json.dump(board, f, indent=2)
    print(f"{len(pts)} circles; wrote {out_path}.pdf and {out_path}.json")


if __name__ == "__main__":
    main()
