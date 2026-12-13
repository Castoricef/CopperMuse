"""Pure NumPy/SciPy vector contour extraction, simplification, and board outline tools."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import ndimage

Point2D = tuple[float, float]


class PolygonWithHoles(BaseModel):
    """Closed exterior polygon with optional interior cutout holes (in mm)."""

    exterior: list[Point2D]
    holes: list[list[Point2D]] = Field(default_factory=list)

    @property
    def net_area_mm2(self) -> float:
        return max(0.0, polygon_area(self.exterior) - sum(polygon_area(h) for h in self.holes))


def generate_rounded_rect_outline(
    width_mm: float,
    height_mm: float,
    *,
    corner_radius_mm: float = 3.0,
    arc_segments: int = 6,
) -> list[Point2D]:
    """Generate a closed clockwise polygon for a rounded-rectangle PCB board outline."""
    r = max(0.0, min(corner_radius_mm, width_mm / 2.0 - 0.1, height_mm / 2.0 - 0.1))
    if r <= 1e-4:
        return [
            (0.0, 0.0),
            (round(width_mm, 4), 0.0),
            (round(width_mm, 4), round(height_mm, 4)),
            (0.0, round(height_mm, 4)),
        ]

    # Corners: top-right, bottom-right, bottom-left, top-left (y increases downward)
    corners = (
        (width_mm - r, r, -math.pi / 2.0, 0.0),
        (width_mm - r, height_mm - r, 0.0, math.pi / 2.0),
        (r, height_mm - r, math.pi / 2.0, math.pi),
        (r, r, math.pi, 3.0 * math.pi / 2.0),
    )
    pts: list[Point2D] = []
    for cx, cy, start_a, end_a in corners:
        for step in range(arc_segments + 1):
            t = step / arc_segments
            ang = start_a + t * (end_a - start_a)
            pts.append((round(cx + r * math.cos(ang), 4), round(cy + r * math.sin(ang), 4)))
    return pts


def signed_polygon_area(points: Sequence[Point2D]) -> float:
    """Compute signed area (positive for clockwise in screen coords where +y is down)."""
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return acc * 0.5


def polygon_area(points: Sequence[Point2D]) -> float:
    """Compute unsigned area of a 2D polygon via the Shoelace formula."""
    return abs(signed_polygon_area(points))


def point_in_polygon(pt: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Ray-casting point-in-polygon test."""
    px, py = pt
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _point_line_distance(pt: Point2D, start: Point2D, end: Point2D) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-9:
        return math.hypot(pt[0] - start[0], pt[1] - start[1])
    return abs(dy * pt[0] - dx * pt[1] + end[0] * start[1] - end[1] * start[0]) / denom


def rdp_simplify(points: Sequence[Point2D], epsilon: float) -> list[Point2D]:
    """Simplify a polyline using the Ramer-Douglas-Peucker algorithm."""
    if len(points) <= 2 or epsilon <= 0:
        return list(points)

    # Iterative stack implementation avoids recursion limits on large contours.
    keep = [False] * len(points)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]

    while stack:
        start_idx, end_idx = stack.pop()
        max_dist = -1.0
        split_idx = -1
        p_start = points[start_idx]
        p_end = points[end_idx]

        for idx in range(start_idx + 1, end_idx):
            d = _point_line_distance(points[idx], p_start, p_end)
            if d > max_dist:
                max_dist = d
                split_idx = idx

        if max_dist > epsilon and split_idx != -1:
            keep[split_idx] = True
            stack.append((start_idx, split_idx))
            stack.append((split_idx, end_idx))

    return [pt for pt, flag in zip(points, keep) if flag]


def simplify_closed_polygon(points: Sequence[Point2D], epsilon: float) -> list[Point2D]:
    """Simplify a closed polygon loop cleanly without breaking closure."""
    if len(points) <= 4 or epsilon <= 0:
        return list(points)

    # Split loop at two farthest points to keep simplification symmetric.
    pts = list(points)
    p0 = pts[0]
    farthest_idx = max(range(1, len(pts)), key=lambda i: (pts[i][0] - p0[0]) ** 2 + (pts[i][1] - p0[1]) ** 2)

    first_half = rdp_simplify(pts[: farthest_idx + 1], epsilon)
    second_half = rdp_simplify([*pts[farthest_idx:], p0], epsilon)
    merged = first_half[:-1] + second_half[:-1]
    return merged if len(merged) >= 3 else pts


def _trace_binary_contours_px(binary_mask: np.ndarray) -> list[list[Point2D]]:
    """Trace closed boundary loops of a binary mask via directed grid-edge marching."""
    mask = binary_mask.astype(bool)
    if not np.any(mask):
        return []

    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    h, w = padded.shape

    # Collect directed unit boundary segments keeping foreground on the right side (clockwise).
    # Coordinates are shifted back by -1 so (0, 0) corresponds to top-left corner of pixel (0, 0).
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edge(p1: tuple[int, int], p2: tuple[int, int]) -> None:
        edges.setdefault(p1, []).append(p2)

    # Top boundaries: padded[y, x] is True and padded[y-1, x] is False -> edge left-to-right
    top_ys, top_xs = np.where(padded[1:, :] & ~padded[:-1, :])
    for y, x in zip(top_ys.tolist(), top_xs.tolist()):
        _add_edge((x - 1, y), (x, y))

    # Bottom boundaries: padded[y, x] is True and padded[y+1, x] is False -> edge right-to-left
    bot_ys, bot_xs = np.where(padded[:-1, :] & ~padded[1:, :])
    for y, x in zip(bot_ys.tolist(), bot_xs.tolist()):
        _add_edge((x, y), (x - 1, y))

    # Right boundaries: padded[y, x] is True and padded[y, x+1] is False -> edge top-to-bottom
    r_ys, r_xs = np.where(padded[:, :-1] & ~padded[:, 1:])
    for y, x in zip(r_ys.tolist(), r_xs.tolist()):
        _add_edge((x, y - 1), (x, y))

    # Left boundaries: padded[y, x] is True and padded[y, x-1] is False -> edge bottom-to-top
    l_ys, l_xs = np.where(padded[:, 1:] & ~padded[:, :-1])
    for y, x in zip(l_ys.tolist(), l_xs.tolist()):
        _add_edge((x, y), (x, y - 1))

    # Suppress unused h, w warnings
    _ = (h, w)

    loops: list[list[Point2D]] = []
    while edges:
        start = next(iter(edges))
        loop: list[tuple[int, int]] = [start]
        curr = start
        prev_dir: tuple[int, int] | None = None

        while True:
            outs = edges.get(curr)
            if not outs:
                break
            # At saddle vertices (degree 2), prefer turning right/continuing cleanly
            if len(outs) == 1 or prev_dir is None:
                nxt = outs.pop()
            else:
                # Choose turn with minimal clockwise angle change
                dx0, dy0 = prev_dir
                # Right turn vector in screen coords (x right, y down) is (-dy0, dx0)
                preferred = (-dy0, dx0)
                best_i = 0
                for idx, cand in enumerate(outs):
                    if (cand[0] - curr[0], cand[1] - curr[1]) == preferred:
                        best_i = idx
                        break
                nxt = outs.pop(best_i)

            if not outs:
                del edges[curr]

            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)

        if len(loop) >= 4:
            # Collapse collinear runs first for clean, fast RDP simplification
            collapsed: list[Point2D] = []
            n = len(loop)
            for i in range(n):
                p_prev = loop[i - 1]
                p_curr = loop[i]
                p_next = loop[(i + 1) % n]
                v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
                v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
                if v1 != v2:
                    collapsed.append((float(p_curr[0]), float(p_curr[1])))
            if len(collapsed) >= 3:
                loops.append(collapsed)

    return loops


def mask_to_shapes_mm(
    binary_mask: np.ndarray,
    *,
    board_width_mm: float,
    board_height_mm: float,
    simplify_mm: float = 0.08,
    min_area_mm2: float = 0.08,
    max_shapes: int = 300,
) -> list[PolygonWithHoles]:
    """Convert a binary mask into hole-aware exterior polygons in millimeters."""
    mask = binary_mask.astype(bool)
    if not np.any(mask):
        return []

    h_px, w_px = mask.shape
    sx = board_width_mm / float(w_px)
    sy = board_height_mm / float(h_px)

    raw_loops = _trace_binary_contours_px(mask)
    exteriors: list[tuple[float, list[Point2D]]] = []
    holes: list[tuple[float, list[Point2D]]] = []

    for loop in raw_loops:
        mm_pts = [(round(x * sx, 4), round(y * sy, 4)) for x, y in loop]
        # In screen coords (+y down), our directed boundary tracer yields positive signed area
        # for exterior contours (clockwise) and negative signed area for interior holes (CCW).
        raw_signed = signed_polygon_area(mm_pts)
        simplified = simplify_closed_polygon(mm_pts, epsilon=simplify_mm)
        area = polygon_area(simplified)
        if area < min_area_mm2 or len(simplified) < 3:
            continue
        rounded_pts = [(round(x, 4), round(y, 4)) for x, y in simplified]
        if raw_signed >= 0:
            exteriors.append((area, rounded_pts))
        else:
            holes.append((area, rounded_pts))

    # Sort exteriors smallest-first when assigning holes so nested islands attach to the tightest parent.
    exteriors_by_size = sorted(exteriors, key=lambda item: item[0])
    shapes = [PolygonWithHoles(exterior=pts) for _, pts in exteriors_by_size]

    for _, hole_pts in holes:
        probe = hole_pts[0]
        for shape in shapes:
            if point_in_polygon(probe, shape.exterior):
                shape.holes.append(hole_pts)
                break

    shapes.sort(key=lambda s: s.net_area_mm2, reverse=True)
    return shapes[:max_shapes]


def mask_to_polygons_mm(
    binary_mask: np.ndarray,
    *,
    board_width_mm: float,
    board_height_mm: float,
    simplify_mm: float = 0.08,
    min_area_mm2: float = 0.08,
    max_polygons: int = 400,
) -> list[list[Point2D]]:
    """Convert a binary mask into simplified exterior vector polygons in millimeters."""
    shapes = mask_to_shapes_mm(
        binary_mask,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
        simplify_mm=simplify_mm,
        min_area_mm2=min_area_mm2,
        max_shapes=max_polygons,
    )
    return [s.exterior for s in shapes]


def extract_shaped_outline(
    subject_mask: np.ndarray,
    *,
    board_width_mm: float,
    board_height_mm: float,
    smooth_mm: float = 0.8,
    simplify_mm: float = 0.25,
) -> list[Point2D]:
    """Extract a single clean outer CNC-routable board outline from a silhouette mask."""
    mask = ndimage.binary_fill_holes(subject_mask.astype(bool))
    h_px, w_px = mask.shape
    px_per_mm = w_px / max(board_width_mm, 1e-6)

    smooth_r = max(1, int(round(smooth_mm * px_per_mm)))
    yy, xx = np.ogrid[-smooth_r : smooth_r + 1, -smooth_r : smooth_r + 1]
    disk = (xx * xx + yy * yy) <= (smooth_r * smooth_r)
    smoothed = ndimage.binary_closing(mask, structure=disk)
    smoothed = ndimage.binary_opening(smoothed, structure=disk)
    smoothed = ndimage.binary_fill_holes(smoothed)

    # Keep only the largest connected silhouette component
    labeled, count = ndimage.label(smoothed)
    if count == 0:
        return generate_rounded_rect_outline(board_width_mm, board_height_mm)
    sizes = ndimage.sum(smoothed, labeled, range(1, count + 1))
    largest_label = int(np.argmax(sizes)) + 1
    main_mask = labeled == largest_label

    polys = mask_to_polygons_mm(
        main_mask,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
        simplify_mm=simplify_mm,
        min_area_mm2=10.0,
        max_polygons=1,
    )
    if not polys:
        return generate_rounded_rect_outline(board_width_mm, board_height_mm)
    return polys[0]
