"""Read visible text in memory using RapidOCR's bundled Chinese/English models."""
from functools import cache
from math import isfinite
from threading import Lock

from PIL import Image, ImageOps

from .models import ContentBlocked
from .moderation import check_text

# One mutable engine for all jobs. Keep its ONNX thread pools small and avoid
# changing global OpenCV settings in the bot's shared interpreter.
_lock = Lock()


@cache
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1,
                    det_limit_type="max", text_score=0.4)


def _aligned_words(boxes):
    """Join nearby fragments on one line, even if OCR returned them out of order."""
    runs = []
    for box in sorted(boxes, key=lambda item: item[0]):
        start, end, top, bottom, _ = box
        nearest = None
        distance = float("inf")
        for run in runs:
            left, right, upper, lower, _ = run[-1]
            overlap = min(bottom, lower) - max(top, upper)
            if overlap < min(bottom - top, lower - upper) / 2:
                continue
            # Use the short side so a long caption cannot bridge a large gap.
            size = min(end - start, bottom - top, right - left, lower - upper)
            gap = start - right
            if -size / 2 <= gap <= 2 * size and abs(gap) < distance:
                nearest, distance = run, abs(gap)
        if nearest is None:
            runs.append([box])
        else:
            nearest.append(box)
    for run in runs:
        if len(run) > 1:
            yield "".join(item[-1] for item in run)


def _split_words(rows):
    boxes = []
    for points, text, _ in rows:
        if points is None or not len(points):
            # No spatial evidence to separate words. Keep the original check.
            yield "".join(word for _, word, _ in rows)
            return
        xs, ys = zip(*points, strict=True)
        if not all(isfinite(n) for n in (*xs, *ys)) or min(xs) >= max(xs) or min(ys) >= max(ys):
            raise ValueError("Invalid OCR coordinates")
        boxes.append((min(xs), max(xs), min(ys), max(ys), text))
    yield from _aligned_words(boxes)
    # Vertical text uses exactly the same proximity test with swapped axes.
    yield from _aligned_words([(y1, y2, x1, x2, word) for x1, x2, y1, y2, word in boxes])


def check_image_text(image: Image.Image) -> None:
    """Synchronous, for the moderation worker. Propagate blocks and OCR failures."""
    if max(image.size) > 1280:
        image = ImageOps.contain(image, (1280, 1280))
    rgb = image.convert("RGB")
    # Pad narrow banners so the detector never stretches a single-pixel side.
    if min(rgb.size) < 32:
        rgb = ImageOps.pad(rgb, (max(32, rgb.width), max(32, rgb.height)), color="white")

    with _lock:
        rows, _ = _engine()(rgb)
    if rows:
        try:
            check_text(*(text for _, text, _ in rows))
            if len(rows) > 1:
                check_text(*_split_words(rows))
        except ContentBlocked:
            raise ContentBlocked("ocr") from None
