from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_matching import shell_style_receipt

from scan_receipts.camera import VideoFileSource
from scan_receipts.config import default_settings
from scan_receipts.database import Repository
from scan_receipts.models import (
    CaptureCandidate,
    DetectionSettings,
    ManualCaptureRequest,
)
from scan_receipts.outline import THOROUGH_WIDTH, find_outline, order_corners
from scan_receipts.page_capture import PageCapture
from scan_receipts.processing import (
    ReceiptProcessor,
    compose_grid,
    encode_output,
    grid_shape,
    process_image,
)
from scan_receipts.recovery import matches_existing_capture


def receipt_frame(label: str = "ONE") -> np.ndarray:
    frame = np.full((600, 800, 3), 35, np.uint8)
    corners = np.array([[190, 45], [610, 60], [635, 555], [170, 540]], np.int32)
    cv2.fillConvexPoly(frame, corners, (245, 245, 238))
    cv2.polylines(frame, [corners], True, (255, 255, 255), 4)
    for y in range(140, 500, 45):
        cv2.line(frame, (230, y), (570, y), (70, 70, 70), 3)
    cv2.putText(
        frame, label, (260, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 3
    )
    return frame


def phone_link_frame(label: str) -> np.ndarray:
    frame = np.zeros((720, 1280, 3), np.uint8)
    active = np.full((720, 520, 3), 35, np.uint8)
    corners = np.array([[165, 120], [365, 130], [380, 610], [150, 600]], np.int32)
    cv2.fillConvexPoly(active, corners, (235, 235, 225))
    cv2.polylines(active, [corners], True, (255, 255, 250), 3)
    cv2.putText(
        active, label, (190, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3
    )
    for y in range(280, 560, 45):
        cv2.line(active, (185, y), (350, y), (80, 80, 80), 2)
    frame[:, 384:904] = active
    return frame


def faint_receipt_with_strong_header() -> np.ndarray:
    """A faint paper edge with an internal box that is stronger than the edge."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    active = np.full((720, 520, 3), 175, np.uint8)
    cv2.rectangle(active, (150, 80), (380, 650), (205, 205, 205), -1)
    cv2.rectangle(active, (165, 100), (365, 210), (80, 80, 80), 4)
    for y in range(260, 620, 45):
        cv2.line(active, (170, y), (360, y), (170, 170, 170), 2)
    frame[:, 384:904] = active
    return frame


def test_manual_redetection_prefers_faint_full_paper_over_strong_header() -> None:
    corners, confidence = find_outline(
        faint_receipt_with_strong_header(), THOROUGH_WIDTH
    )

    assert corners is not None
    assert confidence >= 0.7
    assert corners[:, 1].max() - corners[:, 1].min() > 500


def test_weak_automatic_header_never_crops_away_the_receipt_body() -> None:
    settings = default_settings().output
    settings.minimum_long_edge = 0
    settings.max_width = 0
    settings.enhancement = False
    header = np.array([[548, 100], [750, 100], [750, 212], [548, 212]], np.float32)

    processed = process_image(
        faint_receipt_with_strong_header(), header, 0.51, settings
    )

    # Outer paper is kept; the full Phone Link viewport is not substituted.
    assert processed.shape[0] >= 500
    assert processed.shape[1] < 450


def test_clipped_paper_is_cropped_with_margin_not_full_viewport() -> None:
    settings = default_settings().output
    settings.minimum_long_edge = 0
    settings.max_width = 0
    settings.enhancement = False
    frame = phone_link_frame("CLIPPED")
    # Paper touches the top of the active viewport, which used to zero crop
    # confidence and dump the entire camera frame.
    corners = np.array([[549, 0], [749, 8], [764, 610], [534, 600]], np.float32)

    processed = process_image(frame, corners, 0.40, settings)

    assert processed.shape[1] < 400
    assert processed.shape[0] > processed.shape[1]


def test_recovery_matches_an_existing_capture_by_recording_timestamp() -> None:
    candidate = CaptureCandidate(
        timestamp=42.4,
        frame=np.zeros((10, 10, 3), np.uint8),
    )

    assert matches_existing_capture(candidate, [42.0])
    assert not matches_existing_capture(candidate, [40.0])


def test_processor_preserves_original_never_overwrites_and_flags_near_duplicate(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Replay", settings)
    frame = receipt_frame()
    corners = np.array([[190, 45], [610, 60], [635, 555], [170, 540]], np.float32)
    candidate = CaptureCandidate(1.0, frame, corners=corners)
    processor = ReceiptProcessor(repository)

    first = processor.save_candidate(session.id, candidate, settings.output)
    second = processor.save_candidate(session.id, candidate, settings.output)

    assert first.processed_path != second.processed_path
    assert Path(first.processed_path).stat().st_size >= settings.output.minimum_bytes
    assert Path(first.original_path).exists()
    records = repository.list_receipts(session.id)
    assert len(records) == 2
    assert all(item.duplicate_group for item in records)


def test_small_receipt_is_upscaled_only_when_asked_for() -> None:
    """Interpolation is opt-in, because it destroys the detail it pretends to add."""
    settings = default_settings().output
    small = cv2.resize(receipt_frame(), (240, 420), interpolation=cv2.INTER_AREA)

    assert settings.minimum_long_edge == 0
    assert max(process_image(small, None, 0.0, settings).shape[:2]) == 420

    settings.minimum_long_edge = 1600
    processed = process_image(small, None, 0.0, settings)

    assert max(processed.shape[:2]) == settings.minimum_long_edge


def test_quickbooks_size_floor_is_enforced() -> None:
    settings = default_settings().output
    tiny = np.full((30, 30, 3), 255, np.uint8)
    data, extension = encode_output(tiny, settings)
    assert extension == "jpg"
    assert settings.minimum_bytes <= len(data) <= settings.maximum_bytes


def test_pdf_output_is_one_quickbooks_sized_document() -> None:
    settings = default_settings().output
    settings.format = "PDF"
    data, extension = encode_output(receipt_frame(), settings)
    assert extension == "pdf"
    assert data.startswith(b"%PDF")
    assert data.count(b"%%EOF") == 1
    assert settings.minimum_bytes <= len(data) <= settings.maximum_bytes


def test_a_video_file_goes_through_the_same_capture_as_a_camera(tmp_path: Path) -> None:
    path = tmp_path / "replay.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (800, 600)
    )
    assert writer.isOpened()
    for scene in (np.full((600, 800, 3), 35, np.uint8), receipt_frame()):
        for _ in range(30):
            writer.write(scene)
    writer.release()

    source = VideoFileSource(path)
    source.open()
    capture = PageCapture(DetectionSettings())
    while packet := source.read():
        capture.feed(packet)
    source.close()

    assert len(capture.flush_all()) == 1


def desk_photo(amounts_seed: int, angle: float) -> CaptureCandidate:
    """Whole view of one receipt on a desk whose own marks never change."""
    receipt = shell_style_receipt(amounts_seed)
    height, width = receipt.shape[:2]
    frame = np.full((1080, 1920, 3), 20, np.uint8)
    for x in range(40, 1900, 90):
        cv2.circle(frame, (x, 30 + x % 41), 9, (120, 120, 120), 2)
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 0.8)
    transform[:, 2] += (960 - width / 2, 580 - height / 2)
    placed = cv2.warpAffine(receipt, transform, (1920, 1080))
    frame[placed.any(axis=2)] = placed[placed.any(axis=2)]
    region = (560, 90, 800, 980)
    return CaptureCandidate(float(amounts_seed), frame, region=region)


def test_automatic_photos_keep_the_whole_view_and_group_only_real_repeats(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Desk", settings)
    processor = ReceiptProcessor(repository)

    first, other, again = (
        processor.save_candidate(session.id, desk_photo(seed, angle), settings.output)
        for seed, angle in ((1, 85), (2, 88), (1, -80))
    )

    assert cv2.imread(first.processed_path).shape == (1080, 1920, 3)
    first, other, again = (
        repository.get_receipt(item.id) for item in (first, other, again)
    )
    assert other.duplicate_group is None
    assert first.duplicate_group is not None
    assert first.duplicate_group == again.duplicate_group
    # The review page regroups from the stored files, without the saved prints.
    assert ReceiptProcessor(repository).find_duplicate_groups(session.id) == 1


def test_manual_capture_perspective_corrects_the_receipt_inside_the_selected_area(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    frame = receipt_frame("MANUAL")
    processor = ReceiptProcessor(repository)
    request = ManualCaptureRequest(2.0, frame, (0.15, 0.02, 0.70, 0.96))

    record = processor.save_manual(
        session.id, request, settings.output
    )

    stored = json.loads(record.edit_json)
    saved_corners = np.asarray(stored["auto_corners"], np.float32)
    expected = np.array([[190, 45], [610, 60], [635, 555], [170, 540]], np.float32)
    assert record.quality_flag is None
    assert np.abs(order_corners(saved_corners) - order_corners(expected)).max() <= 30.0
    processed = cv2.imread(record.processed_path, cv2.IMREAD_COLOR)
    assert processed is not None
    assert processed.mean() > 150.0


def test_manual_capture_without_a_detectable_receipt_saves_the_selection_flagged(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    frame = receipt_frame("MANUAL")
    processor = ReceiptProcessor(repository)
    request = ManualCaptureRequest(2.0, frame, (0.0, 0.0, 0.12, 0.9))

    record = processor.save_manual(
        session.id, request, settings.output
    )

    stored = json.loads(record.edit_json)
    assert record.quality_flag == "manual-crop"
    assert stored["auto_corners"] is None
    assert stored["crop"] == [0, 0, 96, 540]
    original = cv2.imread(record.original_path, cv2.IMREAD_COLOR)
    assert original.shape == frame.shape


def test_manual_capture_of_an_already_captured_receipt_joins_its_duplicate_deck(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    processor = ReceiptProcessor(repository)
    automatic = desk_photo(1, 85)
    processor.save_candidate(session.id, automatic, settings.output)

    manual = processor.save_manual(
        session.id,
        ManualCaptureRequest(3.0, automatic.frame, (0.25, 0.05, 0.50, 0.90)),
        settings.output,
    )

    records = repository.list_receipts(session.id)
    assert [item.sequence for item in records] == [1, 2]
    assert manual.duplicate_group is not None
    assert records[0].duplicate_group == records[1].duplicate_group


def test_manual_capture_crops_the_whole_receipt_not_a_stronger_inner_edge(
    tmp_path: Path,
) -> None:
    """The reported bug: a receipt whose printed content out-edges its own paper
    was cropped to a band of itself, because detection ran on the isolated
    selection where a fraction-of-frame area floor means far fewer pixels."""
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    frame = faint_receipt_with_strong_header()
    expected, _confidence = find_outline(frame)
    processor = ReceiptProcessor(repository)

    record = processor.save_manual(
        session.id,
        ManualCaptureRequest(2.0, frame, (0.39, 0.194, 0.235, 0.61)),
        settings.output,
    )

    saved = np.asarray(json.loads(record.edit_json)["auto_corners"], np.float32)
    assert np.abs(order_corners(saved) - order_corners(expected)).max() <= 4.0


def test_manual_capture_ignores_a_quad_covering_a_sliver_of_the_selection(
    tmp_path: Path,
) -> None:
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    frame = np.full((720, 1280, 3), 30, np.uint8)
    cv2.rectangle(frame, (400, 300), (460, 340), (240, 240, 235), -1)
    processor = ReceiptProcessor(repository)

    record = processor.save_manual(
        session.id,
        ManualCaptureRequest(2.0, frame, (0.25, 0.30, 0.35, 0.35)),
        settings.output,
    )

    stored = json.loads(record.edit_json)
    assert stored["auto_corners"] is None
    assert stored["crop"] == [320, 216, 448, 252]
    assert record.quality_flag == "manual-crop"


def test_manual_capture_keeps_the_drawn_area_when_detection_finds_a_fragment(
    tmp_path: Path,
) -> None:
    """The drawn area bounds the result. A quad that fills only part of it is a
    piece of the receipt, not the receipt, however confident detection is."""
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    processor = ReceiptProcessor(repository)

    record = processor.save_manual(
        session.id,
        ManualCaptureRequest(
            2.0, faint_receipt_with_strong_header(), (0.3125, 0.0833, 0.3906, 0.8333)
        ),
        settings.output,
    )

    stored = json.loads(record.edit_json)
    assert stored["auto_corners"] is None
    assert stored["crop"] == [400, 60, 500, 600]
    assert record.quality_flag == "manual-crop"


def test_exact_area_manual_capture_saves_the_selection_without_detecting(
    tmp_path: Path,
) -> None:
    """Exact-area mode keeps the drawn rectangle verbatim. Enhancement still runs;
    only the detect-and-straighten step is skipped."""
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Manual", settings)
    frame = receipt_frame("EXACT")
    processor = ReceiptProcessor(repository)
    region = (0.15, 0.02, 0.70, 0.96)

    detected = processor.save_manual(
        session.id,
        ManualCaptureRequest(1.0, frame, region),
        settings.output,
    )
    exact = processor.save_manual(
        session.id,
        ManualCaptureRequest(2.0, frame, region, exact_area=True),
        settings.output,
    )

    assert json.loads(detected.edit_json)["auto_corners"] is not None
    stored = json.loads(exact.edit_json)
    assert stored["auto_corners"] is None
    assert stored["crop"] == [120, 12, 560, 576]
    assert exact.quality_flag is None
    saved = cv2.imread(exact.processed_path, cv2.IMREAD_COLOR)
    assert saved.shape[1] / saved.shape[0] == pytest.approx(560 / 576, abs=0.02)


def solid(width: int, height: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.full((height, width, 3), color, np.uint8)


def color_bounds(sheet: np.ndarray, color: tuple[int, int, int]) -> tuple[int, int]:
    """Width and height of the region painted in `color`."""
    mask = np.all(sheet == np.array(color, np.uint8), axis=2)
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[-1] - columns[0] + 1), int(rows[-1] - rows[0] + 1)


def combined_session(tmp_path: Path, count: int):
    settings = default_settings()
    settings.receipt_root = str(tmp_path / "Receipts")
    settings.video_root = str(tmp_path / "Videos")
    repository = Repository(tmp_path / "history.sqlite3")
    session = repository.create_session("Replay", settings)
    processor = ReceiptProcessor(repository)
    corners = np.array([[190, 45], [610, 60], [635, 555], [170, 540]], np.float32)
    for index in range(count):
        frame = receipt_frame(f"RECEIPT {index}")
        processor.save_candidate(
            session.id,
            CaptureCandidate(float(index), frame, corners=corners),
            settings.output,
        )
    return repository, processor, session, settings


def test_combined_grid_is_as_square_as_the_count_allows() -> None:
    assert grid_shape(9) == (3, 3)
    assert grid_shape(4) == (2, 2)
    assert grid_shape(3) == (2, 2)
    assert grid_shape(2) == (1, 2)
    assert grid_shape(6) == (2, 3)


def test_combined_sheet_keeps_every_receipt_whole_and_unstretched() -> None:
    tall = solid(60, 180, (0, 0, 255))
    sheet = compose_grid([tall, tall], 800)

    assert sheet.shape[1] == 800
    width, height = color_bounds(sheet, (0, 0, 255))
    # Both cells hold the same tall receipt, so the painted region spans one row.
    assert height / (width / 2) == pytest.approx(180 / 60, abs=0.15)


def test_combining_hides_the_sources_but_keeps_their_files(tmp_path: Path) -> None:
    repository, processor, session, settings = combined_session(tmp_path, 3)
    sources = repository.list_receipts(session.id)

    sheet = processor.combine_receipts(session.id, sources, settings.output)

    assert [item.id for item in repository.list_receipts(session.id)] == [sheet.id]
    assert all(Path(item.processed_path).exists() for item in sources)
    assert all(Path(item.original_path).exists() for item in sources)
    assert json.loads(sheet.edit_json)["combined_from"] == [
        item.id for item in sources
    ]
    size = Path(sheet.processed_path).stat().st_size
    assert settings.output.minimum_bytes <= size <= settings.output.maximum_bytes
    assert repository.get_session(session.id).receipt_count == 1


def test_uncombine_restores_the_sources_and_removes_the_sheet(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("scan_receipts.processing.send2trash", os.remove)
    repository, processor, session, settings = combined_session(tmp_path, 3)
    sources = repository.list_receipts(session.id)
    sheet = processor.combine_receipts(session.id, sources, settings.output)

    processor.uncombine(sheet)

    assert [item.id for item in repository.list_receipts(session.id)] == [
        item.id for item in sources
    ]
    assert not Path(sheet.processed_path).exists()
    assert repository.get_receipt(sheet.id).deleted


def test_deleting_a_combined_sheet_also_deletes_the_receipts_it_absorbed(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("scan_receipts.processing.send2trash", os.remove)
    repository, processor, session, settings = combined_session(tmp_path, 3)
    sources = repository.list_receipts(session.id)
    sheet = processor.combine_receipts(session.id, sources, settings.output)

    processor.trash(sheet)

    assert repository.list_receipts(session.id) == []
    assert not any(Path(item.processed_path).exists() for item in sources)
    assert all(repository.get_receipt(item.id).deleted for item in sources)


def test_combining_refuses_more_receipts_than_the_configured_maximum(
    tmp_path: Path,
) -> None:
    repository, processor, session, settings = combined_session(tmp_path, 4)
    sources = repository.list_receipts(session.id)

    with pytest.raises(ValueError):
        processor.combine_receipts(session.id, sources, settings.output, maximum=3)

    with pytest.raises(ValueError):
        processor.combine_receipts(session.id, sources[:1], settings.output)


def test_a_combined_sheet_cannot_be_combined_again(tmp_path: Path) -> None:
    repository, processor, session, settings = combined_session(tmp_path, 4)
    sources = repository.list_receipts(session.id)
    sheet = processor.combine_receipts(session.id, sources[:2], settings.output)

    with pytest.raises(ValueError):
        processor.combine_receipts(
            session.id, [sheet, *repository.list_receipts(session.id)[1:]],
            settings.output,
        )


def test_trash_keeps_the_row_of_a_receipt_whose_files_cannot_be_removed(
    tmp_path: Path, monkeypatch
) -> None:
    repository, processor, session, settings = combined_session(tmp_path, 3)
    sources = repository.list_receipts(session.id)
    sheet = processor.combine_receipts(session.id, sources, settings.output)
    blocked = sources[1]

    def refuse_one(path: str) -> None:
        if path == blocked.processed_path:
            raise OSError(5, "The Recycle Bin is unavailable", path)
        os.remove(path)

    monkeypatch.setattr("scan_receipts.processing.send2trash", refuse_one)

    with pytest.raises(OSError, match=blocked.filename):
        processor.trash(sheet)

    assert not repository.get_receipt(blocked.id).deleted
    assert repository.get_receipt(sources[0].id).deleted
    assert repository.get_receipt(sources[2].id).deleted
    assert repository.get_receipt(sheet.id).deleted
