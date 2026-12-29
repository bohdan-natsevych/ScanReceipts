"""Automatic capture for a fixed camera: photograph the view once a page lies still.

The view is compared with two references. Against itself a moment ago, to know
whether anything is moving; against the empty desk, to know whether something is
lying there. Neither needs the outline of the receipt or the colour of a hand.

A page is kept in memory while it stays down, so a better frame of the same page
can still replace it, and is handed over once it is removed or another page has
taken its place.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .models import (
    CaptureCandidate,
    DetectionMetrics,
    DetectionSettings,
    DetectorState,
    FramePacket,
)

log = logging.getLogger(__name__)

VIEW_WIDTH = 800
# Side of one block in view pixels: about the height of two lines of print.
BLOCK = 10
# Pixels of the motion image per block side.
SMALL_PER_BLOCK = 2

# Grey levels. Sensor noise averages out well below both at this scale.
MOVED_LEVELS = 12
COVERED_LEVELS = 20

# How far back motion is measured. Long enough for a slow hand to show, short
# enough to leave most of the second a receipt is typically left lying.
MOTION_LAG = 0.17

# Standard deviation inside a block above which it holds print or an edge. The
# grain of a desk under a lamp reaches 12.
PRINT_CONTRAST = 14.0
# Correlation above which two blocks show the same print in the same place.
SAME_PRINT = 0.7
# The same page, not moved, keeps at least this share of its printed blocks...
VISIBLE_SHARE = 0.4
# ...and hardly any block shows other print instead. A hand hides print; only a
# different page replaces it, even one printed from the same template.
UNCHANGED_SHARE = 0.85

# Share of the view a page must cover.
MINIMUM_PAGE = 0.01
# Movement is judged against the size of the page, but never against less than
# this share of the view, or noise on an empty desk would count as movement.
MOTION_FLOOR = 0.05
# Fewer new printed blocks than this is a change of light, not a page: even a
# blank sheet brings its outline.
MINIMUM_PRINT_BLOCKS = 12

# Blocks something must cover to be told from noise: about a fingertip.
COVER_BLOCKS = 12

FOCUS_SPREAD = 0.15
FOCUS_TIMEOUT = 2.0
OVEREXPOSED_LEVEL = 250
OVEREXPOSED_SHARE = 0.02
# How long a washed-out page waits for the camera to be turned down.
EXPOSURE_TIMEOUT = 1.5

SHARPER = 1.15
MORE_PRINT = 1.05


class _View:
    """One frame reduced to what the comparisons need."""

    def __init__(self, view: np.ndarray) -> None:
        self.view = view
        self.small = cv2.resize(
            view,
            None,
            fx=SMALL_PER_BLOCK / BLOCK,
            fy=SMALL_PER_BLOCK / BLOCK,
            interpolation=cv2.INTER_AREA,
        ).astype(np.int16)
        rows, columns = view.shape[0] // BLOCK, view.shape[1] // BLOCK
        blocks = (
            view.reshape(rows, BLOCK, columns, BLOCK)
            .swapaxes(1, 2)
            .reshape(rows, columns, BLOCK * BLOCK)
            .astype(np.float32)
        )
        level = blocks.mean(axis=-1, keepdims=True)
        self.level = level[..., 0]
        blocks -= level
        length = np.linalg.norm(blocks, axis=-1)
        self.printed = length / BLOCK > PRINT_CONTRAST
        self.pattern = blocks / (length[..., None] + 1e-3)

    @classmethod
    def of(cls, gray: np.ndarray) -> _View:
        height, width = gray.shape
        target = max(BLOCK, round(height * VIEW_WIDTH / width) // BLOCK * BLOCK)
        return cls(
            cv2.resize(gray, (VIEW_WIDTH, target), interpolation=cv2.INTER_AREA)
        )

    def same_print(self, other: _View) -> np.ndarray:
        """Per block: does the other view hold the same pattern here?"""
        return (self.pattern * other.pattern).sum(axis=-1) > SAME_PRINT

    def new_print(self, desk: _View) -> np.ndarray:
        return self.printed & ~self.same_print(desk)

    def page_on(self, desk: _View) -> np.ndarray:
        """Blocks where this view differs from the desk, by brightness or print."""
        covered = np.abs(self.small - desk.small) > COVERED_LEVELS
        rows, columns = self.printed.shape
        per_block = covered.reshape(
            rows, SMALL_PER_BLOCK, columns, SMALL_PER_BLOCK
        ).sum(axis=(1, 3))
        return (per_block * 2 >= SMALL_PER_BLOCK**2) | self.new_print(desk)


@dataclass(slots=True)
class _Shot:
    """A full frame that may become a photo."""

    packet: FramePacket
    view: _View
    page: np.ndarray
    region: tuple[int, int, int, int]
    sharpness: float
    flag: str | None = None

    @property
    def print_blocks(self) -> int:
        return int(np.count_nonzero(self.view.printed & self.page))

    def shows_same_placement(self, other: _Shot) -> bool:
        printed = self.view.printed & self.page
        total = int(np.count_nonzero(printed))
        if total < MINIMUM_PRINT_BLOCKS:
            moved = np.abs(self.view.small - other.view.small) > MOVED_LEVELS
            return float(np.mean(moved)) < MOTION_FLOOR
        in_both = printed & other.view.printed
        same = np.count_nonzero(in_both & self.view.same_print(other.view))
        return same >= VISIBLE_SHARE * total and same >= UNCHANGED_SHARE * (
            np.count_nonzero(in_both)
        )

    def uncovered_since(self, earlier: _Shot) -> int:
        """Blocks something lay on in the earlier shot, less those it lies on now.

        Both shots show the same placement, so whatever else differs lies on top
        of it: over the desk it adds to the page, over the paper it is neither
        print nor as bright as the paper around it.
        """
        uncovered = np.count_nonzero(earlier.page) - np.count_nonzero(self.page)
        in_place = self.view.printed & self.page & earlier.view.printed & earlier.page
        in_place &= self.view.same_print(earlier.view)
        # Bare blocks beside print seen in both shots are certain to be paper.
        beside_print = cv2.dilate(in_place.astype(np.uint8), np.ones((3, 3))) > 0
        both = self.page & earlier.page
        bare = beside_print & both & ~self.view.printed & ~earlier.view.printed
        if bare.any():
            uncovered += np.count_nonzero(earlier._not_paper(bare) & both)
            uncovered -= np.count_nonzero(self._not_paper(bare) & both)
        return int(uncovered)

    def _not_paper(self, bare: np.ndarray) -> np.ndarray:
        level = self.view.level
        return ~self.view.printed & (
            np.abs(level - np.median(level[bare])) > COVERED_LEVELS
        )


def _region(page: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Bounding box of the page in full-resolution pixels."""
    rows, columns = np.flatnonzero(page.any(axis=1)), np.flatnonzero(page.any(axis=0))
    height, width = shape[:2]
    top = int(rows[0]) * height // page.shape[0]
    bottom = (int(rows[-1]) + 1) * height // page.shape[0]
    left = int(columns[0]) * width // page.shape[1]
    right = (int(columns[-1]) + 1) * width // page.shape[1]
    return left, top, right - left, bottom - top


def _cut_off(page: np.ndarray) -> tuple[str, ...]:
    """Edges of the view the page runs past."""
    borders = {
        "left": page[:, 0],
        "right": page[:, -1],
        "top": page[0],
        "bottom": page[-1],
    }
    return tuple(
        name for name, blocks in borders.items() if np.count_nonzero(blocks) >= 3
    )


def _sharpness(gray: np.ndarray, region: tuple[int, int, int, int]) -> float:
    x, y, width, height = region
    area = gray[y : y + height, x : x + width]
    horizontal = cv2.Sobel(area, cv2.CV_16S, 1, 0, ksize=3)
    vertical = cv2.Sobel(area, cv2.CV_16S, 0, 1, ksize=3)
    return (
        cv2.norm(horizontal, cv2.NORM_L2SQR) + cv2.norm(vertical, cv2.NORM_L2SQR)
    ) / max(1, area.size)


class PageCapture:
    """Turns a stream of frames into one photo per page laid under the camera."""

    def __init__(self, settings: DetectionSettings) -> None:
        self.settings = settings
        self._last_analysis_at = -math.inf
        self._last_metrics = DetectionMetrics()
        self._history: deque[tuple[float, np.ndarray]] = deque()
        self._desk: _View | None = None
        self._desk_packet: FramePacket | None = None
        # The first still view is taken for the desk. Seeing it again after a page
        # has come and gone proves it.
        self._desk_confirmed = False
        self._still_since: float | None = None
        self._best: _Shot | None = None
        self._focus: deque[tuple[float, float]] = deque()
        self._kept: _Shot | None = None
        self._photos = 0
        self._ready: deque[CaptureCandidate] = deque()

    def reset(self) -> None:
        log.debug("Resetting page capture")
        self.__init__(self.settings)

    def feed(
        self, packet: FramePacket
    ) -> tuple[DetectionMetrics, CaptureCandidate | None]:
        interval = 1.0 / max(1.0, self.settings.target_analysis_fps)
        if packet.timestamp - self._last_analysis_at + 1e-6 < interval:
            return self._last_metrics, None
        self._last_analysis_at = packet.timestamp
        gray = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
        self._last_metrics = self._analyse(packet, gray, _View.of(gray))
        self._last_metrics.photos = self._photos
        return self._last_metrics, self._ready.popleft() if self._ready else None

    def flush_all(self) -> list[CaptureCandidate]:
        """Hand over whatever is still held when the stream ends."""
        if self._best is not None and (
            self._kept is None or not self._kept.shows_same_placement(self._best)
        ):
            self._release_kept()
            self._kept = self._best
        self._best = None
        self._release_kept()
        pending = list(self._ready)
        self._ready.clear()
        return pending

    def _analyse(
        self, packet: FramePacket, gray: np.ndarray, view: _View
    ) -> DetectionMetrics:
        now = packet.timestamp
        metrics = DetectionMetrics(timestamp=now)
        page = (
            np.zeros(view.printed.shape, bool)
            if self._desk is None
            else view.page_on(self._desk)
        )
        metrics.page_share = float(np.mean(page))
        metrics.motion = self._motion(now, view, metrics.page_share)
        if metrics.motion > self.settings.motion_limit:
            self._still_since = None
            self._best = None
            self._focus.clear()
            metrics.state = (
                DetectorState.LEARNING if self._desk is None else DetectorState.MOTION
            )
            metrics.message = (
                "Clear the desk" if self._desk is None else "Waiting for a still view"
            )
            return metrics
        if self._still_since is None:
            self._still_since = now
        stable = now - self._still_since >= self.settings.stable_seconds

        if self._desk is None:
            metrics.state = DetectorState.LEARNING
            metrics.message = "Clear the desk"
            if stable:
                self._learn_desk(view, packet)
            return metrics
        if metrics.page_share < MINIMUM_PAGE:
            self._desk_is_empty(view)
            metrics.state = DetectorState.READY
            metrics.message = "Lay down a receipt"
            return metrics

        shot = self._measure(packet, gray, view, page, metrics)
        settled = self._settle(shot, now, stable, metrics)
        if settled is not None:
            self._accept(settled, metrics)
        elif self._kept is not None and self._kept.shows_same_placement(shot):
            self._announce(metrics)
        return metrics

    def _motion(self, now: float, view: _View, page_share: float) -> float:
        """Changed area as a share of the page, so a small receipt counts too."""
        self._history.append((now, view.small))
        while len(self._history) > 1 and self._history[1][0] <= now - MOTION_LAG:
            self._history.popleft()
        then, earlier = self._history[0]
        if then > now - MOTION_LAG or earlier.shape != view.small.shape:
            return 1.0
        changed = float(np.mean(np.abs(view.small - earlier) > MOVED_LEVELS))
        return changed / max(page_share, MOTION_FLOOR)

    def _learn_desk(self, view: _View, packet: FramePacket) -> None:
        log.info("Learned the empty desk at %.3f", packet.timestamp)
        self._desk = view
        self._desk_packet = packet
        self._desk_confirmed = False
        self._still_since = None

    def _desk_is_empty(self, view: _View) -> None:
        if self._kept is not None:
            self._release_kept()
            self._desk_packet = None
            self._desk_confirmed = True
        self._best = None
        self._focus.clear()
        # Follows slow daylight changes and averages out sensor noise.
        self._desk = _View(cv2.addWeighted(self._desk.view, 0.9, view.view, 0.1, 0.0))

    def _measure(
        self,
        packet: FramePacket,
        gray: np.ndarray,
        view: _View,
        page: np.ndarray,
        metrics: DetectionMetrics,
    ) -> _Shot:
        region = _region(page, gray.shape)
        shot = _Shot(packet, view, page, region, _sharpness(gray, region))
        levels = view.view[
            np.repeat(np.repeat(page, BLOCK, axis=0), BLOCK, axis=1)
        ]
        metrics.region = region
        metrics.sharpness = shot.sharpness
        metrics.paper_level = float(np.median(levels))
        metrics.overexposed = float(np.mean(levels >= OVEREXPOSED_LEVEL))
        metrics.cut_off = _cut_off(page)
        return shot

    def _settle(
        self, shot: _Shot, now: float, stable: bool, metrics: DetectionMetrics
    ) -> _Shot | None:
        """The best frame of this still stretch, once it is fit to keep."""
        if self._best is None or self._beats(shot, self._best):
            self._best = shot
        self._focus.append((now, shot.sharpness))
        while self._focus[0][0] < now - self.settings.stable_seconds - 1e-6:
            self._focus.popleft()
        metrics.state = DetectorState.SETTLING
        if not stable:
            metrics.message = "Hold still"
            return None
        waited = now - self._still_since
        readings = [value for _, value in self._focus]
        focused = max(readings) - min(readings) <= FOCUS_SPREAD * max(readings)
        if not focused and waited < FOCUS_TIMEOUT:
            metrics.message = "Focusing"
            return None
        washed_out = metrics.overexposed > OVEREXPOSED_SHARE
        if washed_out and waited < EXPOSURE_TIMEOUT:
            metrics.message = "Too bright, turning the camera down"
            return None
        self._best.flag = (
            "overexposed" if washed_out else None if focused else "soft-focus"
        )
        return self._best

    def _accept(self, shot: _Shot, metrics: DetectionMetrics) -> None:
        if self._kept is not None and self._kept.shows_same_placement(shot):
            if self._improves(shot, self._kept):
                self._kept = shot
        elif self._desk_was_a_page(shot.view):
            self._release_desk_page(shot.view, shot.packet)
            metrics.state = DetectorState.READY
            metrics.message = "Lay down a receipt"
            return
        elif np.count_nonzero(shot.view.new_print(self._desk)) < MINIMUM_PRINT_BLOCKS:
            log.info("The light changed; learning the desk again")
            self._release_kept()
            self._learn_desk(shot.view, shot.packet)
            metrics.state = DetectorState.READY
            metrics.message = "Lay down a receipt"
            return
        else:
            self._release_kept()
            self._kept = shot
            self._photos += 1
        self._announce(metrics)

    @staticmethod
    def _announce(metrics: DetectionMetrics) -> None:
        metrics.state = DetectorState.CAPTURED
        metrics.message = "Photo taken"
        if metrics.cut_off:
            metrics.message += (
                f" - the receipt runs off the {' and '.join(metrics.cut_off)} edge"
            )

    @staticmethod
    def _beats(shot: _Shot, best: _Shot) -> bool:
        """Lifting a fingertip is too small a movement to end a still stretch."""
        if best.shows_same_placement(shot):
            uncovered = shot.uncovered_since(best)
            if abs(uncovered) >= COVER_BLOCKS:
                return uncovered > 0
        return shot.sharpness > best.sharpness

    @staticmethod
    def _improves(shot: _Shot, kept: _Shot) -> bool:
        """A hand has left the page, or the lens has found a better focus."""
        uncovered = shot.uncovered_since(kept)
        if abs(uncovered) >= COVER_BLOCKS:
            return uncovered > 0
        if shot.print_blocks > kept.print_blocks * MORE_PRINT:
            return True
        return (
            shot.print_blocks >= kept.print_blocks / MORE_PRINT
            and shot.sharpness > kept.sharpness * SHARPER
        )

    def _desk_was_a_page(self, view: _View) -> bool:
        """The view first taken for the desk held a receipt that is now gone."""
        printed = int(np.count_nonzero(self._desk.printed))
        return (
            not self._desk_confirmed
            and self._desk_packet is not None
            and printed >= MINIMUM_PAGE * view.printed.size
            and np.count_nonzero(view.printed) < 0.1 * printed
        )

    def _release_desk_page(self, desk: _View, packet: FramePacket) -> None:
        first, first_packet = self._desk, self._desk_packet
        page = first.page_on(desk)
        region = _region(page, first_packet.frame.shape)
        self._ready.append(
            self._candidate(_Shot(first_packet, first, page, region, 0.0))
        )
        self._release_kept()
        self._learn_desk(desk, packet)

    def _release_kept(self) -> None:
        if self._kept is not None:
            self._ready.append(self._candidate(self._kept))
            self._kept = None

    @staticmethod
    def _candidate(shot: _Shot) -> CaptureCandidate:
        log.debug(
            "Photo at %.3f, sharpness %.0f%s",
            shot.packet.timestamp,
            shot.sharpness,
            f", flagged {shot.flag}" if shot.flag else "",
        )
        return CaptureCandidate(
            timestamp=shot.packet.timestamp,
            frame=shot.packet.frame,
            region=shot.region,
            quality_flag=shot.flag,
        )
