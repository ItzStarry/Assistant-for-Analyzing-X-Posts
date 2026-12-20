"""Local text-only test images, no files or external model calls."""
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from tools.plugin_src import ocr
from tools.plugin_src.models import ContentBlocked


def caption(text, chinese=False):
    for family in ("msyh.ttc", "simsun.ttc", "NotoSansCJK-Regular.ttc",
                   "PingFang.ttc", "WenQuanYiZenHei.ttf"):
        try:
            font = ImageFont.truetype(family, 56)
            break
        except OSError:
            continue
    else:
        if chinese:
            raise unittest.SkipTest("No Chinese font available for the OCR fixture")
        font = ImageFont.load_default(size=56)
    image = Image.new("RGB", (540, 130), "white")
    ImageDraw.Draw(image).text((12, 10), text, fill="black", font=font)
    return image


def box(text, x, y, width=24, height=24):
    return [[[x, y], [x + width, y], [x + width, y + height], [x, y + height]], text, .95]


class OcrTests(unittest.TestCase):
    def test_local_ocr_safe_caption_and_blank(self):
        ocr.check_image_text(caption("Welcome"))
        ocr.check_image_text(Image.new("RGB", (400, 180), "white"))

    def test_local_ocr_ratings_and_english(self):
        for label in ("NSFW", "18+", "ELECTION"):
            with self.subTest(label=label), self.assertRaises(ContentBlocked):
                ocr.check_image_text(caption(label))

    def test_local_ocr_chinese(self):
        ocr.check_image_text(caption("春暖花开", chinese=True))
        for label in ("政治敏感", "血腥暴力"):
            with self.subTest(label=label), self.assertRaises(ContentBlocked):
                ocr.check_image_text(caption(label, chinese=True))

    def test_words_split_across_boxes(self):
        with patch.object(ocr, "_engine") as factory:
            factory.return_value.return_value = ([[[], "政", .96], [[], "治", .95]], [])
            with self.assertRaises(ContentBlocked):
                ocr.check_image_text(Image.new("RGB", (34, 2000)))

    def check_boxes(self, *boxes):
        with patch.object(ocr, "_engine") as factory:
            factory.return_value.return_value = (list(boxes), [])
            ocr.check_image_text(Image.new("RGB", (800, 800)))

    def test_distant_captions_do_not_make_a_new_word(self):
        for x, y in ((600, 15), (10, 590), (390, 480), (230, 60)):
            with self.subTest(x=x, y=y):
                self.check_boxes(box("蓝色", 10, 10, 200), box("情绪", x, y, 200))

    def test_horizontal_and_vertical_neighbours_form_words(self):
        examples = [
            [box("W", 101, 10), box("N", 10, 12), box("F", 70, 11), box("S", 40, 10)],
            [box("治", 11, 40), box("政", 10, 10)],
            [box("血", 10, 10), box("其他字幕", 25, 500, 150), box("腥", 40, 10)],
        ]
        for rows in examples:
            with self.subTest(rows=rows), self.assertRaises(ContentBlocked):
                self.check_boxes(*rows)

    def test_single_box_still_blocks_and_bad_geometry_is_not_a_pass(self):
        with self.assertRaises(ContentBlocked):
            self.check_boxes(box("NSFW", 10, 10), box("OK", 650, 710))
        with self.assertRaises(ValueError):
            self.check_boxes(box("one", 10, 10), box("two", float("nan"), 710))

    def test_engine_failure_is_not_a_pass(self):
        with patch.object(ocr, "_engine", side_effect=RuntimeError("OCR error")):
            with self.assertRaises(RuntimeError):
                ocr.check_image_text(Image.new("RGB", (12, 8)))
