"""Printable calibration board: two tag36h11 markers and contact circles on
the grid of legacy/apriltag_grid.py, with a JSON description for the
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

Target wall (--wall, calibration/wall_board.pdf + .json): what real.rod_servo works
on, larger than the camera's view so that tags stay in it while the drone moves.
Four US Tabloid sheets (11 x 17 in, 431.8 x 279.4 mm, landscape; one PDF page
each) glued TL TR / BL BR, 863.6 x 558.8 mm. Each sheet: four 50 mm tags (ids
10-25, row by row from the top-left of the wall) at its quarter points -- a
215.9 x 139.7 mm grid that runs on across the seams -- with 12.5 mm (two
modules) of white around each, and one 140 mm circle, filled light blue to be
seen from afar (light gray on a black-and-white printer), with a white 10 mm
face ring at its center, between its own four tags. Wall frame: origin at the seam cross, +X right, +Y up,
+Z out of the paper. The PDF is vector (exact sizes, nothing rasterized) and kept
plain for display: the sheet's name and "up" arrows, the tag ids, the circle's
name, a 100 mm bar, and marks for gluing (draw_alignment_marks): quarter rings at
the seam cross and a half circle with a tick at each seam's outer end, which make
whole circles and straight lines when the sheets are placed right. Align those,
not the paper edges. To check a print (no text on it): the bar 100 mm, the tags
50 mm, a tag's black edge 82.95 / 44.85 mm from the left-right / top-bottom
paper edges.

Print at 100 % ("actual size"), then check the 100 mm scale bar and the tags'
40 mm (wall: 50 mm) with a ruler. If the print came out scaled, describe the
board as printed instead: --measured-tag-mm sets the tags' black square, and
--measured-bar-mm scales the layout (tag centers, circles; on the wall each
sheet's content about its page center, the sheets staying butted at their paper
edges). This rewrites only the JSON, which the calibration scripts read; the PDF
stays as designed. (A4 landscape printed "fit to page" on US Letter comes out at
0.9407.)

    conda activate lerobot
    python -m tools.make_tag_board        # calibration/tag_board.pdf + .json
    python -m tools.make_tag_board --measured-tag-mm 37 --measured-bar-mm 94
    python -m tools.make_tag_board --target [--measured-tag-mm ...]   # calibration/target_board.*
    python -m tools.make_tag_board --wall [--measured-tag-mm ...]     # calibration/wall_board.*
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


# ------------------------------------------------------------ the 2 x 2 target wall (--wall)

WALL_OUT = os.path.join(ROOT, "calibration", "wall_board")
WALL_PAGE_MM = (431.8, 279.4)                # US Tabloid / Ledger, 11 x 17 in, landscape (the lab's printers)
WALL_TAG_MM = 50.0
WALL_QUIET_MM = 2 * WALL_TAG_MM / 8          # two modules: a blurred tag doesn't run into ink nearby
WALL_CIRCLE_MM = 140.0
WALL_CIRCLE_FILL = (0.70, 0.85, 1.00)         # light blue (RGB 0-1): the targets seen from afar
WALL_SHEETS = (("TL", "top-left", 0, 0), ("TR", "top-right", 0, 1),     # name, row from the top, column
               ("BL", "bottom-left", 1, 0), ("BR", "bottom-right", 1, 1))
WALL_FIRST_ID = 10                           # ids 10-25: none shared with the A4 boards' 0 and 1
ALIGN_RINGS_MM = (15.0, 30.0)                # the center mark: rings around the seam cross
ALIGN_END_MM = 30.0                          # seam-end marks this far in from the wall's outer edge
ALIGN_HALF_MM, ALIGN_TICK_MM = 12.0, 18.0    # their half circle's radius, their tick's length on each side


def wall_page():
    """(page size, tag centers, circle center, scale bar's left end), page mm from its top-left.
    The tags sit at the quarter points, so their grid -- half the page each way -- runs on
    evenly across butted seams; the circle in the middle; the bar below the bottom tags' ids."""
    w, h = WALL_PAGE_MM
    tags = ((w / 4, h / 4), (3 * w / 4, h / 4), (w / 4, 3 * h / 4), (3 * w / 4, 3 * h / 4))
    return (w, h), tags, (w / 2, h / 2), (w / 2 - 50, 3 * h / 4 + 49.25)


def wall_items(scale=1.0):
    """(tags, circles, sheets) in the wall frame, m: origin at the seam cross, +X right,
    +Y up. scale: the print's -- each page's content about its center; the sheets are
    butted at their paper edges, so their pitch stays the paper's."""
    (w, h), tag_at, center, _ = wall_page()
    tags, circles, sheets = [], [], {}
    for name, long_name, row, col in WALL_SHEETS:
        cx, cy = (col - 0.5) * w, (0.5 - row) * h      # page center, wall mm

        def at(u, v):   # page mm (from the top-left, y down) -> wall m
            return [round((cx + scale * (u - center[0])) / 1000, 7),
                    round((cy - scale * (v - center[1])) / 1000, 7), 0.0]

        for u, v in tag_at:
            r, c = 2 * row + int(v > center[1]), 2 * col + int(u > center[0])
            tags.append({"id": WALL_FIRST_ID + 4 * r + c, "sheet": name, "xyz_m": at(u, v)})
        circles.append({"name": f"C{len(circles) + 1}", "sheet": name, "i": 2 * col - 1, "j": 1 - 2 * row,
                        "xyz_m": at(*center)})
        sheets[name] = {"position": long_name, "page_mm": [w, h], "center_m": at(*center)}
    return sorted(tags, key=lambda t: t["id"]), circles, sheets


def wall_json(tag_mm=None, bar_mm=None):
    """The wall as printed: design sizes, or the measured tag side and layout scale."""
    tag_scale = 1.0 if tag_mm is None else tag_mm / WALL_TAG_MM
    layout = 1.0 if bar_mm is None else bar_mm / 100.0
    if tag_mm is not None and bar_mm is None:
        layout = tag_scale
    tags, circles, sheets = wall_items(layout)
    board = {
        "frame": "wall: origin at the seam cross of the 2 x 2 Tabloid sheets (TL TR / BL BR), +X right, +Y up, "
                 "+Z out of the paper",
        "layout": "2 x 2 Tabloid (11 x 17 in) wall (tools.make_tag_board --wall)",
        "tag_family": "tag36h11",
        "tag_size_m": WALL_TAG_MM * tag_scale / 1000,
        "tags": tags,
        "circle_diameter_m": WALL_CIRCLE_MM * layout / 1000,
        "face_diameter_m": FACE_MM * layout / 1000,
        "circles": circles,
        "sheets": sheets,
    }
    if tag_mm is not None or bar_mm is not None:
        board["print"] = {
            "note": "sizes above are as printed: tag_size_m from the measured tag, each sheet's content "
                    "scaled about its page center by the bar",
            "design_tag_mm": WALL_TAG_MM, "measured_tag_mm": tag_mm,
            "design_bar_mm": 100.0, "measured_bar_mm": bar_mm,
            "tag_scale": tag_scale, "layout_scale": layout,
        }
    return board


# Helvetica / Helvetica-Bold advance widths (1/1000 em) of ASCII 32-126, for centering text
_HELV = ([278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 +
         [278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833,
          722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556,
          556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556,
          500, 722, 500, 500, 500, 334, 260, 334, 584])
_HELV_BOLD = ([278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 +
              [333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611,
               833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
               333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389,
               556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584])


class VectorPdf:
    """A minimal vector PDF, drawn in mm from the page's top-left (y down, as the layouts):
    filled shapes, stroked lines and circles, Helvetica text (the standard font, not
    embedded: ASCII only). Exact sizes: nothing is rasterized or scaled."""

    PT = 72 / 25.4   # points per mm

    def __init__(self, page_mm):
        self.w, self.h = page_mm
        self.pages = []

    def new_page(self):
        self.ops = [f"{self.PT:.8f} 0 0 {self.PT:.8f} 0 0 cm 0 g 0 G"]   # user unit: mm, y up; black
        self.pages.append(self.ops)

    def fill_rects(self, rects):
        """[(x, y, w, h)] (top-left corner, mm) filled in one path: abutting ones show no seam."""
        self.ops += [f"{x:.4f} {self.h - y - h:.4f} {w:.4f} {h:.4f} re" for x, y, w, h in rects] + ["f"]

    def fill_polygon(self, pts):
        self.ops.append(" ".join(f"{x:.4f} {self.h - y:.4f} {'m' if k == 0 else 'l'}" for k, (x, y) in enumerate(pts))
                        + " h f")

    def line(self, x0, y0, x1, y1, width):
        self.ops.append(f"{width:.3f} w {x0:.4f} {self.h - y0:.4f} m {x1:.4f} {self.h - y1:.4f} l S")

    def arc(self, cx, cy, r, a0, a1, width):
        """Arc of radius r around (cx, cy) mm from a0 to a1 deg (counterclockwise as seen, 0 = +x,
        90 = up the page), in Bezier pieces of at most 90 deg."""
        n = max(1, int(np.ceil(abs(a1 - a0) / 90.0 - 1e-9)))
        step = np.radians(a1 - a0) / n
        k = 4 / 3 * np.tan(step / 4) * r
        y = self.h - cy
        t = np.radians(a0)
        ops = [f"{width:.3f} w {cx + r * np.cos(t):.4f} {y + r * np.sin(t):.4f} m"]
        for _ in range(n):
            t1 = t + step
            p0, p3 = np.array([np.cos(t), np.sin(t)]) * r, np.array([np.cos(t1), np.sin(t1)]) * r
            c1 = p0 + k * np.array([-np.sin(t), np.cos(t)])
            c2 = p3 - k * np.array([-np.sin(t1), np.cos(t1)])
            ops.append(" ".join(f"{cx + q[0]:.4f} {y + q[1]:.4f}" for q in (c1, c2, p3)) + " c")
            t = t1
        self.ops.append(" ".join(ops) + " S")

    def _circle_path(self, cx, cy, r):
        k, y = 0.5522847498 * r, self.h - cy
        return (f"{cx + r:.4f} {y:.4f} m "
                f"{cx + r:.4f} {y + k:.4f} {cx + k:.4f} {y + r:.4f} {cx:.4f} {y + r:.4f} c "
                f"{cx - k:.4f} {y + r:.4f} {cx - r:.4f} {y + k:.4f} {cx - r:.4f} {y:.4f} c "
                f"{cx - r:.4f} {y - k:.4f} {cx - k:.4f} {y - r:.4f} {cx:.4f} {y - r:.4f} c "
                f"{cx + k:.4f} {y - r:.4f} {cx + r:.4f} {y - k:.4f} {cx + r:.4f} {y:.4f} c h")

    def circle(self, cx, cy, r, width):
        self.ops.append(f"{width:.3f} w {self._circle_path(cx, cy, r)} S")

    def fill_circle(self, cx, cy, r, rgb):
        """A disc of color rgb (0-1 each); black again afterwards."""
        self.ops.append(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg {self._circle_path(cx, cy, r)} f 0 g")

    @staticmethod
    def text_width(s, size, bold=False):
        table = _HELV_BOLD if bold else _HELV
        return size * sum(table[ord(ch) - 32] for ch in s) / 1000

    def text(self, x, y, s, size, bold=False, center=True):
        """Text with its baseline at y (mm), centered on x (or starting there); size: em, mm."""
        if not all(32 <= ord(ch) <= 126 for ch in s):
            raise ValueError(f"PDF text must be printable ASCII: {s!r}")
        x0 = x - self.text_width(s, size, bold) / 2 if center else x
        esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"BT /{'F2' if bold else 'F1'} {size:.3f} Tf {x0:.4f} {self.h - y:.4f} Td ({esc}) Tj ET")

    def save(self, path, title):
        objs = []

        def add(body):
            objs.append(body)
            return len(objs)

        f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        pages = add(None)
        box = f"[0 0 {self.w * self.PT:.4f} {self.h * self.PT:.4f}]"
        kids = []
        for ops in self.pages:
            data = "\n".join(ops).encode("ascii")
            content = add(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
            kids.append(add(f"<< /Type /Page /Parent {pages} 0 R /MediaBox {box} /Contents {content} 0 R "
                            f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> >>".encode()))
        objs[pages - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
        root = add(f"<< /Type /Catalog /Pages {pages} 0 R >>".encode())
        info = add(f"<< /Title ({title}) /Producer (tools.make_tag_board) >>".encode())
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for n, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
        out += (f"trailer\n<< /Size {len(objs) + 1} /Root {root} 0 R /Info {info} 0 R >>\n"
                f"startxref\n{xref}\n%%EOF\n").encode()
        with open(path, "wb") as f:
            f.write(out)


def draw_vector_tag(pdf, dictionary, tag_id, cx, cy, side):
    """A tag36h11 marker (1-module black border) centered at (cx, cy) mm, side mm: its black
    modules as rectangles, row runs merged."""
    bits = cv2.aruco.generateImageMarker(dictionary, tag_id, 8, borderBits=1) < 128   # one pixel per module
    m = side / 8
    x0, y0 = cx - side / 2, cy - side / 2
    rects = []
    for r in range(8):
        c = 0
        while c < 8:
            if bits[r, c]:
                c1 = c
                while c1 < 8 and bits[r, c1]:
                    c1 += 1
                rects.append((x0 + c * m, y0 + r * m, (c1 - c) * m, m))
                c = c1
            else:
                c += 1
    pdf.fill_rects(rects)


def draw_alignment_marks(pdf, row, col, w, h):
    """Marks across the seams this sheet shares, for gluing (page mm). The center mark: quarter
    rings at the sheet's inner corner, which make two whole rings around the seam cross on a
    well-assembled wall. Each seam's outer end (ALIGN_END_MM in from the wall's edge): half a
    circle and a tick across the seam on either side -- a whole circle and a straight line when
    the sheets neither slide along the seam nor turn. Align these, not the paper edges: a
    printer may shift its content against the paper by a millimeter or two."""
    ix, iy = (w, 0.0)[col], (h, 0.0)[row]              # the inner corner: right / left, bottom / top
    # the quarter inside the page (angles counterclockwise, 0 = right, 90 = up): TL up-left, TR up-right,
    # BL down-left, BR down-right
    a0 = {(0, 0): 90, (0, 1): 0, (1, 0): 180, (1, 1): 270}[(row, col)]
    for r in ALIGN_RINGS_MM:
        pdf.arc(ix, iy, r, a0, a0 + 90, 0.5)
    # the vertical seam (to the left or right): its end near the wall's top or bottom edge
    v = ALIGN_END_MM if row == 0 else h - ALIGN_END_MM
    sx = 1 if col == 0 else -1                           # into the page from that seam
    pdf.arc(ix, v, ALIGN_HALF_MM, 90 if col == 0 else -90, 270 if col == 0 else 90, 0.5)
    pdf.line(ix, v, ix - sx * ALIGN_TICK_MM, v, 0.5)
    # the horizontal seam (above or below): its end near the wall's left or right edge
    u = ALIGN_END_MM if col == 0 else w - ALIGN_END_MM
    pdf.arc(u, iy, ALIGN_HALF_MM, 0 if row == 0 else 180, 180 if row == 0 else 360, 0.5)
    pdf.line(u, iy, u, iy + (-ALIGN_TICK_MM if row == 0 else ALIGN_TICK_MM), 0.5)


def make_wall(tag_mm=None, bar_mm=None):
    """calibration/wall_board.pdf (4 vector Tabloid pages) and .json; with measurements, the
    JSON only."""
    (w, h), tag_at, center, bar = wall_page()
    if tag_mm is not None or bar_mm is not None:
        board = wall_json(tag_mm, bar_mm)
        pr = board["print"]
        print(f"as printed: tag {board['tag_size_m'] * 1e3:.2f} mm (scale {pr['tag_scale']:.4f}), "
              f"layout scale {pr['layout_scale']:.4f} -> tag grid {w / 2 * pr['layout_scale']:.1f} x "
              f"{h / 2 * pr['layout_scale']:.1f} mm on each sheet")
        if abs(pr["tag_scale"] / pr["layout_scale"] - 1) > 0.005:
            print(f"WARNING: tag scale and layout scale differ by {(pr['tag_scale'] / pr['layout_scale'] - 1) * 100:+.1f} "
                  f"%. A printer scales uniformly, so one measurement is probably off.")
        if abs(pr["layout_scale"] - 1) > 0.002:
            print("NOTE: a scaled print also moves each sheet's content against its paper edges, so the tags no "
                  "longer run on evenly across the seams; this JSON accounts for it. Reprinting at 100 % is better.")
        with open(WALL_OUT + ".json", "w") as f:
            json.dump(board, f, indent=2)
        print(f"wrote {WALL_OUT}.json (PDF unchanged)")
        return
    board = wall_json()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    pdf = VectorPdf((w, h))
    for name, long_name, row, col in WALL_SHEETS:
        pdf.new_page()
        tags = [t for t in board["tags"] if t["sheet"] == name]      # in tag_at's order (ids ascending)
        for (u, v), t in zip(tag_at, tags):
            draw_vector_tag(pdf, dictionary, t["id"], u, v, WALL_TAG_MM)
            pdf.text(u, v + WALL_TAG_MM / 2 + WALL_QUIET_MM + 3.5, f"id {t['id']}", 3.0)
        cx, cy = center
        pdf.fill_circle(cx, cy, WALL_CIRCLE_MM / 2, WALL_CIRCLE_FILL)    # light: seen from afar
        pdf.fill_circle(cx, cy, FACE_MM / 2, (1.0, 1.0, 1.0))           # a white bull's eye: the face ring
        pdf.circle(cx, cy, WALL_CIRCLE_MM / 2, 0.5)
        pdf.circle(cx, cy, FACE_MM / 2, 0.3)
        arm = WALL_CIRCLE_MM / 2 + 3
        pdf.line(cx - arm, cy, cx + arm, cy, 0.2)
        pdf.line(cx, cy - arm, cx, cy + arm, 0.2)
        circle = next(c for c in board["circles"] if c["sheet"] == name)
        pdf.text(cx, cy + WALL_CIRCLE_MM / 2 + 10.5, circle["name"], 5.0, bold=True)
        title = f"{name}  {long_name}"
        pdf.text(cx, 20.0, title, 7.0, bold=True)
        half = pdf.text_width(title, 7.0, bold=True) / 2 + 9
        for x in (cx - half, cx + half):                          # "this side up" arrows
            pdf.fill_polygon([(x, 12.5), (x + 3, 16.5), (x + 1, 16.5), (x + 1, 20.5), (x - 1, 20.5), (x - 1, 16.5),
                              (x - 3, 16.5)])
        x0, y0 = bar
        pdf.line(x0, y0, x0 + 100, y0, 0.3)
        for k in range(11):
            pdf.line(x0 + 10 * k, y0, x0 + 10 * k, y0 - (4.0 if k % 5 == 0 else 2.5), 0.2)
        pdf.text(x0 + 50, y0 + 5.5, "100 mm", 3.0)
        draw_alignment_marks(pdf, row, col, w, h)
    os.makedirs(os.path.dirname(WALL_OUT), exist_ok=True)
    pdf.save(WALL_OUT + ".pdf", "wall_board")
    with open(WALL_OUT + ".json", "w") as f:
        json.dump(board, f, indent=2)
    edge = (w / 4 - WALL_TAG_MM / 2, h / 4 - WALL_TAG_MM / 2)
    print(f"{len(board['tags'])} tags, {len(board['circles'])} circles on {len(WALL_SHEETS)} Tabloid "
          f"pages (tag edge to paper edge {edge[0]:.2f} / {edge[1]:.2f} mm); wrote {WALL_OUT}.pdf and {WALL_OUT}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured-tag-mm", type=float, help="black square side as printed (JSON only)")
    ap.add_argument("--measured-bar-mm", type=float, help="the 100 mm scale bar as printed (JSON only)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--target", action="store_true",
                       help="the A4 target board (calibration/target_board.*) instead")
    which.add_argument("--wall", action="store_true",
                       help="the 2 x 2 target wall for real.rod_servo (calibration/wall_board.*) instead")
    args = ap.parse_args()
    if args.wall:
        return make_wall(args.measured_tag_mm, args.measured_bar_mm)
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
