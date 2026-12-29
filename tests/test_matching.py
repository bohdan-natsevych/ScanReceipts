"""Duplicate detection: repeats of one receipt against lookalikes of the same form."""

from __future__ import annotations

import cv2
import numpy as np

from scan_receipts.matching import ReceiptPrint, same_receipt


def shell_style_receipt(amounts_seed: int) -> np.ndarray:
    """A printed template every receipt shares, plus the lines that differ."""
    image = np.full((1000, 420, 3), 225, np.uint8)
    template = [
        "TRANSACTION RECORD", "CANADA PRODUCTS", "Tax Description", "Offer Discount",
        "GST tax on", "PST tax on", "Sub Total", "Change", "TYPE: PRE-AUTH",
        "NO SIGNATURE", "IMPORTANT retain", "CUSTOMER COPY", "Scanner Rewards",
    ]
    random = np.random.default_rng(amounts_seed)
    for row, text in enumerate(template):
        y = 50 + row * 70
        cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50,) * 3, 2)
        digits = "".join(str(value) for value in random.integers(0, 10, 16))
        cv2.putText(
            image, digits, (20, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50,) * 3, 2
        )
    return image


def laid_down(image: np.ndarray, angle: float, gain: float = 1.0) -> np.ndarray:
    height, width = image.shape[:2]
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 0.9)
    transform[:, 2] += (600 - width / 2, 600 - height / 2)
    desk = cv2.warpAffine(image, transform, (1200, 1200), borderValue=(15, 15, 15))
    return np.clip(desk * gain, 0, 255).astype(np.uint8)


def test_the_same_receipt_laid_down_again_is_recognised() -> None:
    receipt = shell_style_receipt(1)

    first = ReceiptPrint.of(laid_down(receipt, 4))
    again = ReceiptPrint.of(laid_down(receipt, -170, gain=0.8))

    assert same_receipt(first, again)


def test_two_receipts_from_the_same_form_are_not_duplicates() -> None:
    """Two Shell receipts of session 13 were grouped on their shared template."""
    first = ReceiptPrint.of(laid_down(shell_style_receipt(1), 4))
    second = ReceiptPrint.of(laid_down(shell_style_receipt(2), 5))

    assert not same_receipt(first, second)


def test_a_view_without_print_matches_nothing() -> None:
    blank = ReceiptPrint.of(np.full((600, 800, 3), 20, np.uint8))

    assert not same_receipt(blank, blank)
