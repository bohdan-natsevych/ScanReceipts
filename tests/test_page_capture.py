"""Automatic capture on synthetic desk scenes: what is photographed, and when."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest

from scan_receipts.models import (
    CaptureCandidate,
    DetectionMetrics,
    DetectionSettings,
    DetectorState,
    FramePacket,
)
from scan_receipts.page_capture import PageCapture

WIDTH, HEIGHT = 960, 540
FPS = 15.0
# BGR. The warm tone is what white paper measured under the operator's lamp
# scaled up; its chroma is inside the range usually taken for skin.
WARM_PAPER = (178, 198, 214)
HAND = (95, 125, 190)

Scene = Callable[[], np.ndarray]


def dark_desk() -> np.ndarray:
    """Black desk with a warm pool of lamp light in the upper left."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    pool = np.exp(-(((x - 90) ** 2) / 50000.0 + ((y - 110) ** 2) / 45000.0))
    level = 12 + 95 * pool
    return np.stack([level * 0.78, level * 0.9, level], axis=-1)


def white_desk() -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), 205.0, np.float32)


def page(
    seed: int,
    size: tuple[int, int] = (620, 220),
    centre: tuple[int, int] = (480, 280),
    angle: float = 6.0,
    tone: tuple[int, int, int] = WARM_PAPER,
    printed: bool = True,
    desk: np.ndarray | None = None,
    blank_tail: int = 0,
) -> np.ndarray:
    """A receipt lying on the desk; `seed` decides what is printed on it."""
    width, height = size
    random = np.random.default_rng(seed)
    paper = np.full((height, width, 3), tone, np.uint8)
    if printed:
        ink = tuple(int(value * 0.35) for value in tone)
        for row in range(12, height - 12, 13):
            x = 14
            while x < width - 30 - blank_tail:
                word = int(random.integers(8, 34))
                if random.random() < 0.7:
                    cv2.rectangle(paper, (x, row), (x + word, row + 5), ink, -1)
                x += word + int(random.integers(5, 14))
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    transform[:, 2] += (centre[0] - width / 2, centre[1] - height / 2)
    placed = cv2.warpAffine(paper, transform, (WIDTH, HEIGHT))
    mask = cv2.warpAffine(
        np.full((height, width), 255, np.uint8), transform, (WIDTH, HEIGHT)
    )
    scene = (dark_desk() if desk is None else desk).copy()
    scene[mask > 127] = placed[mask > 127]
    return scene


def with_hand(
    scene: np.ndarray, centre: tuple[int, int], size: tuple[int, int] = (85, 120)
) -> np.ndarray:
    covered = scene.astype(np.uint8).copy()
    cv2.ellipse(covered, centre, size, 20, 0, 360, HAND, -1)
    return covered.astype(np.float32)


def with_striped_sleeve(scene: np.ndarray) -> np.ndarray:
    """An arm across the desk below the receipt, in a shirt as busy as print."""
    covered = scene.astype(np.uint8).copy()
    covered[430:530, 300:] = (60, 60, 60)
    for x in range(300, WIDTH, 16):
        covered[430:530, x : x + 8] = (200, 200, 200)
    return covered.astype(np.float32)


class Desk:
    """Plays scenes to the capture logic the way a camera would."""

    def __init__(self, noise: float = 3.0, **settings) -> None:
        self.capture = PageCapture(DetectionSettings(**settings))
        random = np.random.default_rng(1)
        self.grain = [
            random.normal(0, noise, (HEIGHT, WIDTH, 1)).astype(np.float32)
            for _ in range(7)
        ]
        self.now = 0.0
        self.saved: list[CaptureCandidate] = []
        self.metrics: list[DetectionMetrics] = []

    def feed(self, scene: np.ndarray) -> DetectionMetrics:
        grain = self.grain[len(self.metrics) % len(self.grain)]
        frame = np.clip(scene + grain, 0, 255).astype(np.uint8)
        metrics, candidate = self.capture.feed(FramePacket(self.now, frame))
        self.metrics.append(metrics)
        if candidate is not None:
            self.saved.append(candidate)
        self.now += 1.0 / FPS
        return metrics

    def show(self, scene: np.ndarray, seconds: float) -> tuple[float, float]:
        """Hold one scene still; returns the time span it was in view."""
        started = self.now
        for _ in range(round(seconds * FPS)):
            self.feed(scene)
        return started, self.now

    def sweep(self, scene: np.ndarray, seconds: float = 0.5) -> None:
        """A hand moves across the scene."""
        steps = round(seconds * FPS)
        for step in range(steps):
            self.feed(with_hand(scene, (150 + step * 640 // steps, 300)))

    def finish(self) -> list[CaptureCandidate]:
        self.saved.extend(self.capture.flush_all())
        return self.saved


def matches(candidate: CaptureCandidate, scene: np.ndarray) -> bool:
    """The saved photo shows exactly this scene, apart from camera noise."""
    difference = np.abs(candidate.frame.astype(np.float32) - scene)
    return float(np.mean(difference.max(axis=-1) > 30)) < 0.002


def test_every_receipt_under_warm_light_is_photographed_while_it_lies_there() -> None:
    """Session 13: warm light made plain paper read as a hand, so no receipt was
    taken in place and leftovers of the previous one were saved instead."""
    desk = Desk()
    empty = dark_desk()
    desk.show(empty, 1.0)
    shown = []
    for seed in range(5):
        scene = page(seed, angle=-8 + 4 * seed)
        desk.sweep(scene)
        shown.append((scene, desk.show(scene, 0.95)))
        desk.sweep(empty)
        desk.show(empty, 1.0)

    saved = desk.finish()

    assert len(saved) == 5
    for candidate, (scene, (start, end)) in zip(saved, shown, strict=True):
        assert matches(candidate, scene)
        assert start <= candidate.timestamp <= end


def test_the_whole_view_is_saved_not_a_crop() -> None:
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1), 1.0)

    (candidate,) = desk.finish()

    assert candidate.frame.shape == (HEIGHT, WIDTH, 3)
    assert candidate.corners is None


def test_an_empty_desk_is_never_photographed() -> None:
    desk = Desk()
    empty = dark_desk()
    desk.show(empty, 2.0)
    for _ in range(3):
        desk.sweep(empty)
        desk.show(empty, 1.0)

    assert desk.finish() == []


def test_a_receipt_that_stays_down_is_photographed_once() -> None:
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1), 6.0)

    assert len(desk.finish()) == 1


def test_a_hand_passing_over_the_receipt_does_not_make_a_second_photo() -> None:
    desk = Desk()
    scene = page(1)
    desk.show(dark_desk(), 1.0)
    desk.show(scene, 1.0)
    desk.sweep(scene)
    desk.show(scene, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


def test_a_resting_hand_is_replaced_by_the_clean_page_once_it_leaves() -> None:
    desk = Desk()
    scene = page(1)
    desk.show(dark_desk(), 1.0)
    desk.show(with_hand(scene, (560, 330)), 1.0)
    desk.show(scene, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


@pytest.mark.parametrize(
    ("centre", "size"),
    [
        pytest.param((690, 300), (25, 40), id="fingertip on the blank tail"),
        pytest.param((480, 480), (85, 70), id="hand on the desk and the margin"),
    ],
)
def test_a_resting_hand_is_replaced_even_when_it_hides_no_print(centre, size) -> None:
    desk = Desk()
    scene = page(1, blank_tail=200)
    desk.show(dark_desk(), 1.0)
    desk.show(with_hand(scene, centre, size), 1.0)
    desk.show(scene, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


@pytest.mark.parametrize(
    "cover",
    [
        pytest.param(lambda scene: with_hand(scene, (560, 330)), id="on the print"),
        pytest.param(
            lambda scene: with_hand(scene, (690, 300), (25, 40)), id="on the blank tail"
        ),
        pytest.param(with_striped_sleeve, id="striped sleeve"),
    ],
)
def test_a_hand_that_comes_to_rest_later_does_not_replace_the_clean_page(cover) -> None:
    desk = Desk()
    scene = page(1, blank_tail=200)
    desk.show(dark_desk(), 1.0)
    desk.show(scene, 1.0)
    desk.show(cover(scene), 1.5)
    desk.show(dark_desk(), 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


def test_stapled_pages_flipped_without_clearing_the_desk_are_each_saved() -> None:
    desk = Desk()
    pages = [page(seed) for seed in (1, 2, 3)]
    desk.show(dark_desk(), 1.0)
    for scene in pages:
        desk.sweep(scene)
        desk.show(scene, 0.9)

    saved = desk.finish()

    assert len(saved) == 3
    assert all(matches(*pair) for pair in zip(saved, pages, strict=True))


def test_stapled_pages_held_open_by_a_still_hand_are_each_saved() -> None:
    """Someone flipping a stapled receipt often has to keep the page down."""
    desk = Desk()
    pages = [with_hand(page(seed), (250, 330)) for seed in (1, 2, 3)]
    desk.show(dark_desk(), 1.0)
    for scene in pages:
        desk.sweep(scene)
        desk.show(scene, 0.9)

    saved = desk.finish()

    assert len(saved) == 3
    assert all(matches(*pair) for pair in zip(saved, pages, strict=True))


def test_a_small_receipt_is_not_photographed_while_it_slides_into_place() -> None:
    desk = Desk()
    small = {"size": (150, 90), "angle": 0.0}
    desk.show(dark_desk(), 1.0)
    for step in range(20):
        desk.feed(page(1, centre=(250 + step * 12, 280), **small))
    final = page(1, centre=(490, 280), **small)
    desk.show(final, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, final)


def test_white_paper_on_a_white_desk_is_found_by_its_print() -> None:
    desk = Desk()
    empty = white_desk()
    scene = page(1, tone=(210, 210, 210), desk=empty)
    desk.show(empty, 1.0)
    desk.sweep(scene)
    desk.show(scene, 1.0)
    desk.sweep(empty)
    desk.show(empty, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


def test_a_receipt_already_down_at_the_start_is_not_lost() -> None:
    desk = Desk()
    first, second, empty = page(1), page(2), dark_desk()
    desk.show(first, 1.0)
    for scene in (empty, second, empty):
        desk.sweep(scene)
        desk.show(scene, 1.0)

    saved = desk.finish()

    assert len(saved) == 2
    assert matches(saved[0], first)
    assert matches(saved[1], second)


def test_switching_the_lamp_on_is_not_a_receipt() -> None:
    desk = Desk()
    dim, lit = dark_desk() * 0.3, dark_desk() + 40
    desk.show(dim, 1.0)
    desk.show(lit, 2.0)
    scene = page(1, desk=lit)
    desk.sweep(scene)
    desk.show(scene, 1.0)
    desk.sweep(lit)
    desk.show(lit, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)


def test_a_photo_waits_until_the_lens_has_focused() -> None:
    """The first receipt of session 13 lay still for a second before it was sharp."""
    desk = Desk()
    scene = page(1)
    desk.show(dark_desk(), 1.0)
    for sigma in (5.0, 5.5, 6.0, 5.0, 4.4, 3.8, 3.2, 2.6, 2.0, 1.4, 0.9, 0.5):
        blurred = cv2.GaussianBlur(scene, (0, 0), sigma)
        metrics = desk.feed(blurred)
        assert metrics.state != DetectorState.CAPTURED
    desk.show(scene, 1.0)

    (candidate,) = desk.finish()

    assert matches(candidate, scene)
    assert candidate.quality_flag is None


def test_a_lens_that_never_settles_still_yields_a_flagged_photo() -> None:
    desk = Desk()
    scene = page(1)
    desk.show(dark_desk(), 1.0)
    for step in range(60):
        desk.feed(cv2.GaussianBlur(scene, (0, 0), 1.0 if step % 2 else 1.8))

    (candidate,) = desk.finish()

    assert candidate.quality_flag == "soft-focus"


def test_a_washed_out_receipt_waits_for_the_camera_then_is_flagged() -> None:
    desk = Desk()
    scene = page(1, tone=(255, 255, 255))
    desk.show(dark_desk(), 1.0)
    waiting = [desk.feed(scene) for _ in range(12)]
    assert all(item.state != DetectorState.CAPTURED for item in waiting)
    assert waiting[-1].overexposed > 0.3
    desk.show(scene, 2.0)

    (candidate,) = desk.finish()

    assert candidate.quality_flag == "overexposed"


@pytest.mark.parametrize(
    ("centre", "edge"), [((250, 280), "left"), ((710, 280), "right")]
)
def test_a_receipt_running_out_of_view_is_reported(centre, edge) -> None:
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1, centre=centre, angle=0.0), 1.0)

    assert desk.metrics[-1].state == DetectorState.CAPTURED
    assert desk.metrics[-1].cut_off == (edge,)
    assert edge in desk.metrics[-1].message


def test_a_receipt_fully_in_view_is_not_reported_as_cut_off() -> None:
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1), 1.0)

    assert desk.metrics[-1].cut_off == ()


def test_the_operator_is_told_when_the_desk_is_known_and_the_photo_taken() -> None:
    desk = Desk()
    first = desk.feed(dark_desk())
    desk.show(dark_desk(), 1.0)
    ready = desk.metrics[-1]
    desk.show(page(1), 1.0)

    assert first.state == DetectorState.LEARNING
    assert ready.state == DetectorState.READY
    assert desk.metrics[-1].state == DetectorState.CAPTURED


def test_a_taken_photo_stays_announced_and_is_counted_once_per_page() -> None:
    """The count drives the sound; a hand passing over must not repeat it."""
    desk = Desk()
    scene = page(1)
    desk.show(dark_desk(), 1.0)
    desk.show(scene, 1.0)
    for step in range(10):
        desk.feed(cv2.GaussianBlur(scene, (0, 0), 0.6 if step % 2 else 1.1))
        assert desk.metrics[-1].state != DetectorState.SETTLING
    desk.sweep(scene)
    desk.show(scene, 1.0)
    assert desk.metrics[-1].photos == 1
    desk.sweep(page(2))
    desk.show(page(2), 1.0)

    assert desk.metrics[-1].photos == 2


def test_the_candidate_names_the_part_of_the_view_the_receipt_covers() -> None:
    """Duplicates are compared there; the desk around it is always the same."""
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1, size=(300, 200), centre=(500, 260), angle=0.0), 1.0)

    (candidate,) = desk.finish()

    x, y, width, height = candidate.region
    assert abs(x - 350) <= 24 and abs(y - 160) <= 24
    assert abs(width - 300) <= 48 and abs(height - 200) <= 48


def test_reset_forgets_the_desk_and_the_pending_page() -> None:
    desk = Desk()
    desk.show(dark_desk(), 1.0)
    desk.show(page(1), 1.0)

    desk.capture.reset()

    assert desk.capture.flush_all() == []
    assert desk.feed(dark_desk()).state == DetectorState.LEARNING
