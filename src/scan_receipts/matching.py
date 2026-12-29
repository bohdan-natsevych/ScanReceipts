"""Decide whether two photos show the same physical receipt."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LONG_EDGE = 1100
FEATURES = 1500
# Enough consistent points to trust the alignment. Lookalikes from one form also
# pass this on their shared template, so it only decides whether to compare print.
MINIMUM_INLIERS = 20
# How much nearer the best counterpart of a point must be than the second best.
CLEAR_MATCH = 0.72

TILE = 28
# Pixels a tile may be off after alignment; crumpled paper is not flat.
TILE_SHIFT = 6
TILE_CONTRAST = 14.0
TILE_MATCH = 0.75
MINIMUM_TILES = 12
# Share of printed tiles found again in place. Different receipts of one form
# reach 0.64, the same receipt laid down again stays above 0.9.
SAME_RECEIPT = 0.8


@dataclass(frozen=True, slots=True)
class ReceiptPrint:
    """What the comparison needs of one photo; costly to build, cheap to keep."""

    gray: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None

    @classmethod
    def of(cls, image: np.ndarray) -> ReceiptPrint:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        scale = LONG_EDGE / max(gray.shape)
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        keypoints, descriptors = cv2.SIFT_create(FEATURES).detectAndCompute(gray, None)
        return cls(
            gray,
            np.float32([point.pt for point in keypoints]).reshape(-1, 2),
            None if descriptors is None else descriptors.astype(np.uint8),
        )


def same_receipt(left: ReceiptPrint, right: ReceiptPrint) -> bool:
    """Line the photos up, then compare the print itself tile by tile.

    Agreement of the alignment is not enough: every receipt of one shop carries
    the same template, and only the amounts and dates tell two of them apart.
    """
    transform = _alignment(left, right)
    if transform is None:
        return False
    height, width = left.gray.shape
    aligned = cv2.warpPerspective(right.gray, transform, (width, height))
    in_view = cv2.warpPerspective(
        np.full(right.gray.shape, 255, np.uint8), transform, (width, height)
    )
    found = printed = 0
    for y in range(TILE_SHIFT, height - TILE - TILE_SHIFT, TILE):
        for x in range(TILE_SHIFT, width - TILE - TILE_SHIFT, TILE):
            tile = left.gray[y : y + TILE, x : x + TILE]
            if (
                tile.std() < TILE_CONTRAST
                or in_view[y : y + TILE, x : x + TILE].min() == 0
            ):
                continue
            printed += 1
            around = aligned[
                y - TILE_SHIFT : y + TILE + TILE_SHIFT,
                x - TILE_SHIFT : x + TILE + TILE_SHIFT,
            ]
            match = cv2.matchTemplate(around, tile, cv2.TM_CCOEFF_NORMED)
            found += float(match.max()) > TILE_MATCH
    return printed >= MINIMUM_TILES and found >= SAME_RECEIPT * printed


def _alignment(left: ReceiptPrint, right: ReceiptPrint) -> np.ndarray | None:
    if (
        left.descriptors is None
        or right.descriptors is None
        or min(len(left.points), len(right.points)) < MINIMUM_INLIERS
    ):
        return None
    source, target = _paired_points(right, left)
    if len(source) < MINIMUM_INLIERS:
        return None
    transform, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 5.0)
    if transform is None or int(inliers.sum()) < MINIMUM_INLIERS:
        return None
    return transform


def _paired_points(
    source: ReceiptPrint, target: ReceiptPrint
) -> tuple[np.ndarray, np.ndarray]:
    """Points of `source` with one clear counterpart in `target`.

    A review compares every pair of a session, and one matrix product is several
    times faster than OpenCV's brute-force matcher.
    """
    left = source.descriptors.astype(np.float32)
    right = target.descriptors.astype(np.float32)
    distances = (
        np.square(left).sum(axis=1)[:, None]
        + np.square(right).sum(axis=1)[None]
        - 2 * left @ right.T
    )
    rows = np.arange(len(left))
    nearest = distances.argmin(axis=1)
    best = distances[rows, nearest]
    distances[rows, nearest] = np.inf
    clear = best < CLEAR_MATCH**2 * distances.min(axis=1)
    return source.points[clear], target.points[nearest[clear]]
