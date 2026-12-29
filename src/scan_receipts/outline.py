"""Find the outline of a receipt, for manual capture and for reprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Share of the frame an outline must enclose to be considered at all.
MINIMUM_AREA = 0.015

LIVE_WIDTH = 800
THOROUGH_WIDTH = 1400


def find_outline(
    frame: np.ndarray, analysis_width: int = LIVE_WIDTH
) -> tuple[np.ndarray | None, float]:
    """Full-resolution corners of the most receipt-like outline, and confidence."""
    x, y, width, height = active_viewport(frame)
    view = frame[y : y + height, x : x + width]
    scale = min(1.0, analysis_width / width)
    if scale < 1.0:
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners, confidence = _rank_outlines(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
    if corners is None:
        return None, 0.0
    return corners / scale + np.array([x, y], dtype=np.float32), confidence


def order_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    result = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    result[0] = points[np.argmin(sums)]  # top-left
    result[2] = points[np.argmax(sums)]  # bottom-right
    result[1] = points[np.argmin(differences)]  # top-right
    result[3] = points[np.argmax(differences)]  # bottom-left
    return result


def perspective_crop(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    corners = order_corners(corners)
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 2 or height < 2:
        return image.copy()
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(
        image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE
    )


@dataclass(frozen=True, slots=True)
class ReceiptContentEvidence:
    edge_density: float
    spatial_coverage: float
    line_count: int


def receipt_content_evidence(image: np.ndarray) -> ReceiptContentEvidence:
    """Measure text/line structure at the receipt's own aspect ratio."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    scale = 480.0 / max(height, width)
    normalized = cv2.resize(
        gray,
        (max(48, round(width * scale)), max(48, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    margin_y = max(4, normalized.shape[0] // 20)
    margin_x = max(4, normalized.shape[1] // 20)
    interior = normalized[margin_y:-margin_y, margin_x:-margin_x]
    edges = cv2.Canny(interior, 60, 140)
    edge_density = float(np.mean(edges > 0))
    cell_height = max(1, interior.shape[0] // 6)
    cell_width = max(1, interior.shape[1] // 6)
    cells = [
        edges[y : y + cell_height, x : x + cell_width]
        for y in range(0, cell_height * 6, cell_height)
        for x in range(0, cell_width * 6, cell_width)
    ]
    spatial_coverage = sum(float(np.mean(cell > 0)) >= 0.004 for cell in cells) / len(
        cells
    )
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        35,
        minLineLength=max(20, interior.shape[1] // 6),
        maxLineGap=8,
    )
    return ReceiptContentEvidence(
        edge_density=edge_density,
        spatial_coverage=spatial_coverage,
        line_count=0 if lines is None else len(lines),
    )


def _ramp(value: float, low: float, high: float) -> float:
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


COVERAGE_FLOOR = 0.60
LOOSE_COVERAGE_FLOOR = 0.45


def _content_weight(evidence: ReceiptContentEvidence, coverage_floor: float) -> float:
    marked = max(
        min(evidence.edge_density / 0.004, 1.0),
        min(evidence.line_count / 6.0, 1.0),
    )
    return _ramp(evidence.spatial_coverage, coverage_floor, 0.95) * (0.3 + 0.7 * marked)


def paper_mask(blurred: np.ndarray) -> np.ndarray | None:
    """Split paper from the desk by where the two brightness classes actually sit.

    CLAUDE CODE: a fixed bright threshold cannot do this. Under the lamp this
    application is used with, paper peaks around 130-155 grey, so a constant
    written for a brighter room never fires; a constant low enough for this room
    swallows the desk elsewhere. Otsu puts the cut between the two classes
    wherever they are, and the separation check rejects the split it still
    returns for a scene holding no paper, where both classes are desk grain.
    """
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = blurred[mask > 0]
    dark = blurred[mask == 0]
    if bright.size < 64 or dark.size < 64:
        return None
    if float(np.median(bright)) - float(np.median(dark)) < 30.0:
        return None
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2
    )


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.magnitude(
        cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3),
    )


def edge_relief(
    gray: np.ndarray, corners: np.ndarray, magnitude: np.ndarray | None = None
) -> float:
    """How strongly the quad's edge separates what is inside it from what is out.

    CLAUDE CODE: paper has a boundary - intensity steps across it. A pool of
    lamp light has none, so the contour found on one is an iso-brightness line
    through a smooth falloff and scores near 1 however large or bright it is.

    Two readings of that step, and the boundary only has to satisfy one. The
    gradient reading asks whether the outline is steeper than the grain inside
    it; that is the older one, and it fails on the pre-printed forms this
    application is aimed at, whose ruled grid is as steep as their own edge -
    receipt 24's flipped side scored 0.86 with the boundary plainly visible.
    The step reading compares brightness just inside the quad against just
    outside it, measured against the interior's own variation. A ruled form on
    a dark desk cannot cancel that, and a lamp pool cannot fake it.
    """
    if magnitude is None:
        magnitude = gradient_magnitude(gray)
    quad = corners.astype(np.int32)
    filled = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(filled, quad, 255)
    span = max(3, round(min(gray.shape) * 0.03) | 1)
    kernel = np.ones((span, span), np.uint8)
    eroded = cv2.erode(filled, kernel)
    dilated = cv2.dilate(filled, kernel)
    outline = dilated - eroded
    on_outline = magnitude[outline > 0]
    inside = magnitude[eroded > 0]
    if on_outline.size < 20 or inside.size < 50:
        return 0.0
    gradient_relief = float(np.percentile(on_outline, 90)) / (
        float(np.percentile(inside, 75)) + 1e-3
    )

    # CLAUDE CODE: brightness alone cannot tell a boundary from a lamp pool -
    # both are brighter inside than out. What separates them is abruptness, so
    # the crossing is measured against the change over the same distance one
    # band further in. Paper barely changes across that inner band and drops to
    # the desk across the outer one; a pool of light changes by the same amount
    # across both, because it is one smooth falloff, and scores near 1.
    deep = cv2.erode(eroded, kernel)
    inner_band = gray[(eroded - deep) > 0]
    edge_inside = gray[(filled - eroded) > 0]
    edge_outside = gray[(dilated - filled) > 0]
    if inner_band.size < 50 or edge_inside.size < 50 or edge_outside.size < 50:
        return gradient_relief
    edge_level = float(np.median(edge_inside))
    across = abs(edge_level - float(np.median(edge_outside)))
    within = abs(edge_level - float(np.median(inner_band)))
    step_relief = across / (within + 2.0)
    return max(gradient_relief, step_relief)


def document_weight(evidence: ReceiptContentEvidence, relief: float) -> float:
    """Receipt-likeness in [0, 1]; the document gate is >= 0.35.

    CLAUDE CODE: relief multiplies rather than adds because a document without
    an outline is not a document. Interior structure corroborates a boundary,
    it cannot stand in for one - on a grainy table the grain alone scores well
    enough to carry a lamp pool past any additive gate. The floor keeps
    outline-less quads ordered against each other for ranking; it is too low to
    reach the gate on its own.

    CLAUDE CODE: an abrupt outline also decides where coverage starts counting.
    A rectangle drawn round a card and the sheet behind it is two thirds paper
    and a third desk, so a floor of 0.60 scores it zero and the scene is dropped
    - the silent discard ACC-6 forbids, on evidence that otherwise reads as a
    receipt. How sharply the boundary steps is evidence about the paper that
    does not depend on how tightly the rectangle sits on it, so a strong step
    lowers the floor. It cannot lower the ceiling: loose framing still scores
    below tight framing, and `_emit_best_in_window` flags what it emits.
    """
    coverage_floor = COVERAGE_FLOOR - (COVERAGE_FLOOR - LOOSE_COVERAGE_FLOOR) * _ramp(
        relief, 6.0, 12.0
    )
    return _content_weight(evidence, coverage_floor) * (
        0.15 + 0.85 * _ramp(relief, 1.8, 3.0)
    )


def active_viewport(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Exclude true-black letterboxing from portrait virtual cameras."""
    height, width = frame.shape[:2]
    sampled = frame[::8, ::8].mean(axis=2)

    def bounds(values: np.ndarray, full_size: int) -> tuple[int, int]:
        active = np.flatnonzero(
            (values.mean(axis=0) > 3.0) | (values.std(axis=0) > 3.0)
        )
        if active.size == 0:
            return 0, full_size
        start = max(0, int(active[0]) * 8 - 8)
        end = min(full_size, (int(active[-1]) + 1) * 8 + 8)
        if end - start < full_size * 0.2 or end - start > full_size * 0.92:
            return 0, full_size
        return start, end

    x0, x1 = bounds(sampled, width)
    y0, y1 = bounds(sampled.T, height)
    return x0, y0, x1 - x0, y1 - y0


def _rank_outlines(gray: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Corners and confidence of the best outline by size, paper and print."""
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    edges = cv2.Canny(
        blurred, int(max(20, median * 0.55)), int(min(240, median * 1.35))
    )
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(width * height)
    candidates: list[tuple[float, np.ndarray, float, float]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        area = float(cv2.contourArea(contour))
        area_ratio = area / frame_area
        if area_ratio < MINIMUM_AREA or area_ratio > 0.97:
            continue
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approximation) != 4 or not cv2.isContourConvex(approximation):
            rectangle = cv2.boxPoints(cv2.minAreaRect(contour))
            rectangularity = area / max(
                1.0, cv2.contourArea(rectangle.astype(np.float32))
            )
            if rectangularity < 0.65:
                continue
            points = rectangle
            corner_quality = 0.55
        else:
            points = approximation.reshape(4, 2).astype(np.float32)
            corner_quality = 1.0
        ordered = order_corners(points)
        distances = np.minimum.reduce(
            [
                ordered[:, 0],
                ordered[:, 1],
                width - 1 - ordered[:, 0],
                height - 1 - ordered[:, 1],
            ]
        )
        clipping = float(np.mean(distances < max(5, min(width, height) * 0.012)))
        confidence = min(
            1.0, 0.35 + area_ratio * 0.5 + corner_quality * 0.25 - clipping * 0.25
        )
        rank = confidence * (0.08 + min(area_ratio, 0.30))
        candidates.append((rank, ordered, confidence, clipping))
    mask = paper_mask(cv2.GaussianBlur(gray, (9, 9), 0))
    candidates.extend(_paper_quads(gray, mask))
    bright = _detect_bright_document(gray)
    if not candidates:
        return bright[:2] if bright is not None else (None, 0.0)
    # CLAUDE CODE: every quad is re-ranked by how much of it is paper, not
    # only the ones the brightness split produced. A rectangle drawn round a
    # receipt lying at an angle, or round a receipt and its neighbour, is
    # mostly desk, and the edge that matters then lies in the dark where
    # there is no boundary to measure. Preferring the tighter quad fixes the
    # crop and the boundary reading together.
    candidates = [
        (rank * _paper_fill_weight(points, mask), points, confidence, clipping)
        for rank, points, confidence, clipping in candidates
    ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    best: tuple[float, np.ndarray, float, float] | None = None
    magnitude = gradient_magnitude(gray)
    for rank, points, confidence, _clipping in candidates[:5]:
        # CURSOR: the fused score never exceeds the rank and the list is
        # rank-ordered, so once no remaining candidate can win, the content
        # evaluation - the costliest step per frame - is skipped (DET-2).
        if best is not None and rank <= best[0]:
            break
        crop = perspective_crop(gray, points)
        content = document_weight(
            receipt_content_evidence(crop), edge_relief(gray, points, magnitude)
        )
        fused = rank * (0.3 + 0.7 * content)
        if best is None or fused > best[0]:
            best = (fused, points, confidence, content)
    _, points, confidence, content = best
    visibility = float(cv2.contourArea(points) / frame_area)
    if bright is not None:
        bright_points, bright_confidence, bright_visibility, _clipping = bright
        bright_content = document_weight(
            receipt_content_evidence(perspective_crop(gray, bright_points)),
            edge_relief(gray, bright_points, magnitude),
        )
        if (
            bright_content >= 0.35 and bright_content > content
        ) or bright_visibility > visibility * 1.55:
            return bright_points, bright_confidence
    return points, confidence


def _paper_fill_weight(points: np.ndarray, mask: np.ndarray | None) -> float:
    """Rank multiplier in [0.35, 1.0] for the paper fraction of a quad."""
    if mask is None:
        return 1.0
    covered = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(covered, points.astype(np.int32), 255)
    quad_pixels = int(np.count_nonzero(covered))
    if not quad_pixels:
        return 1.0
    fill = float(np.count_nonzero(covered & mask)) / quad_pixels
    return 0.35 + 0.65 * _ramp(fill, 0.55, 0.90)


def _paper_quads(
    gray: np.ndarray, mask: np.ndarray | None
) -> list[tuple[float, np.ndarray, float, float]]:
    """Rank paper-versus-desk regions alongside the edge-derived quads.

    CLAUDE CODE: Canny outlines a receipt only where paper meets desk. A
    hand along one side joins the two into a single contour whose rectangle
    fills barely 40% of its own box, so it never survives the rectangularity
    gate and the receipt reaches the content ranking not at all. A
    brightness split keeps the region solid. These quads are ranked with the
    other candidates rather than overriding them, so a desk blob still loses
    on content.
    """
    if mask is None:
        return []
    height, width = gray.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(width * height)
    quads: list[tuple[float, np.ndarray, float, float]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if float(cv2.contourArea(contour)) / frame_area < MINIMUM_AREA:
            continue
        points = order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))
        quads.extend(_rank_quad(points, frame_area, width, height))
    return quads


def _rank_quad(
    points: np.ndarray, frame_area: float, width: int, height: int
) -> list[tuple[float, np.ndarray, float, float]]:
    area_ratio = float(cv2.contourArea(points)) / frame_area
    if area_ratio < MINIMUM_AREA or area_ratio > 0.90:
        return []
    distances = np.minimum.reduce(
        [
            points[:, 0],
            points[:, 1],
            width - 1 - points[:, 0],
            height - 1 - points[:, 1],
        ]
    )
    clipping = float(np.mean(distances < max(5, min(width, height) * 0.012)))
    confidence = min(1.0, 0.35 + area_ratio * 0.5 + 0.55 * 0.25 - clipping * 0.25)
    rank = confidence * (0.08 + min(area_ratio, 0.30))
    return [(rank, points, confidence, clipping)]


def _detect_bright_document(
    gray: np.ndarray
) -> tuple[np.ndarray, float, float, float] | None:
    """Recover a faint outer paper edge when an internal box wins Canny."""
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    threshold_value = int(np.clip(np.percentile(blurred, 75), 180, 200))
    _, mask = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(width * height)
    best: tuple[float, np.ndarray, float, float, float] | None = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        area_ratio = area / frame_area
        if area_ratio < MINIMUM_AREA or area_ratio > 0.65:
            continue
        points = order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))
        rectangle_area = max(1.0, float(cv2.contourArea(points)))
        rectangularity = area / rectangle_area
        if rectangularity < 0.68:
            continue
        distances = np.minimum.reduce(
            [
                points[:, 0],
                points[:, 1],
                width - 1 - points[:, 0],
                height - 1 - points[:, 1],
            ]
        )
        clipping = float(np.mean(distances < max(5, min(width, height) * 0.012)))
        rank = area_ratio * rectangularity
        confidence = min(
            0.78,
            0.48
            + min(0.12, area_ratio * 0.35)
            + rectangularity * 0.18
            - clipping * 0.20,
        )
        if best is None or rank > best[0]:
            best = (rank, points, confidence, area_ratio, clipping)
    if best is None:
        return None
    _, points, confidence, visibility, clipping = best
    return points, confidence, visibility, clipping
