"""End-to-end policy checks. All media and events are generated in memory locally."""
import asyncio
import io
import json
import logging
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

from tools.plugin_src import api, embed, media, pipeline, screening
from tools.plugin_src.links import post_id
from tools.plugin_src.models import ContentBlocked, Media, Post
from tools.plugin_src.moderation import check_flags, check_text, keyword_policy
from tests.test_images import PHOTO, LOOP, public
from tests.test_media import response
from tests.test_ocr import caption
from tests.test_pipeline import Event, LINK


def encoded(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class RuleTests(unittest.TestCase):
    def test_normalization_rules_and_safe_controls(self):
        for sample in ("18+ 内容", "１８＋", "R-18", "N.S.F.W.", "NSFL", "成人内容",
                       "色\u200b情", "政治敏感", "政 治", "国会选举", "political campaign",
                       "血•腥", "血腥暴力", "graphic violence", "gore", "暴 力", "斬首"):
            with self.subTest(sample=sample), self.assertRaises(ContentBlocked):
                check_text(sample)
        check_text("18 分钟的风景", "18+5=23", "a gorgeous route", "Snowboarding",
                   "从18岁开始跑步", "2026 年图片集", "video gallery")

    def test_rating_boundary_excludes_account_suffix(self):
        check_text("@summer18", "flower18", "https://t.co/AbR18pLZ32")
        for label in ("R18", "R-18G", "注意R18", "#r_18", "１８＋"):
            with self.subTest(label=label), self.assertRaises(ContentBlocked):
                check_text(label)

    def test_warning_shapes(self):
        for sample in ({"possibly_sensitive": True}, {"sensitive_media_warning": {"adult_content": True}},
                       {"sensitiveMediaWarning": {"graphic_violence": 1}},
                       {"legacy": {"possibly_sensitive":"true"}}, {"isSensitive": True}):
            with self.subTest(sample=sample), self.assertRaises(ContentBlocked):
                check_flags(sample)
        check_flags({"possibly_sensitive_editable": True, "sensitive_media_warning": None},
                    {"possibly_sensitive": "false", "sensitive_media_warning":{"other":False}})

    def test_score_decision_checks_the_entire_batch(self):
        safe = [.02, .03, .95]
        frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * 2
        with patch.object(screening, "_model") as model:
            for risky in ([.92, .04, .04], [.04, .92, .04]):
                model.return_value.run.side_effect = None
                model.return_value.run.return_value = [np.array([safe, risky])]
                with self.assertRaises(ContentBlocked):
                    screening._check_batch(frames)
            risky = [.28, .24, .48]
            model.return_value.run.side_effect = [
                [np.array([safe, risky])], [np.array([risky] * 4)]]
            with self.assertRaises(ContentBlocked):
                screening._check_batch(frames)
            model.return_value.run.side_effect = None
            model.return_value.run.return_value = [np.array([safe, [0.0, np.nan, 1.0]])]
            with self.assertRaises(RuntimeError):
                screening._check_batch(frames)

    def test_motion_needs_confirmed_evidence_but_a_still_does_not(self):
        frame = [np.zeros((224,224,3), dtype=np.uint8)]
        uncertain = np.array([[.04, .65, .31]])
        safe_votes = np.array([[.04, .15, .81]]*4)
        with patch.object(screening, "_predict", side_effect=[uncertain, safe_votes]):
            self.assertEqual(screening._check_batch(frame, sequence=True), 0)
        with patch.object(screening, "_predict", side_effect=[uncertain, safe_votes]):
            screening._check_batch(frame)
        with patch.object(screening, "_predict", side_effect=[uncertain, uncertain.repeat(4, axis=0)]):
            self.assertEqual(screening._check_batch(frame, sequence=True), 1)
        with patch.object(screening, "_predict", side_effect=[uncertain, uncertain.repeat(4, axis=0)]):
            with self.assertRaises(ContentBlocked):
                screening._check_batch(frame)
        strong = np.array([[.95, .02, .03]])
        with patch.object(screening, "_predict", return_value=strong) as check, \
                self.assertRaises(ContentBlocked):
            screening._check_batch(frame, sequence=True)
        check.assert_called_once()

    def test_borderline_gif_requires_agreement_at_original_scale(self):
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        frame[:, :10] = 200
        # Rounded score profiles only, no source media or identifiers.
        for score, mirror, expected in (
            ([.07, .46, .47], [.07, .56, .37], 0),
            ([.07, .56, .37], [.06, .28, .66], 0),
            ([.07, .53, .40], [.06, .54, .40], 1),
            ([.07, .48, .45], [.06, .88, .06], 1),
        ):
            votes = np.array([[.09, .62, .29]] * 4 + [mirror])
            with self.subTest(score=score), patch.object(
                screening, "_predict", side_effect=[np.array([score]), votes]
            ) as predict:
                result = screening._check_batch([frame], sequence=True, gif=True)
                self.assertEqual(result, expected)
                views = predict.call_args.args[0]
                self.assertEqual(len(views), 5)
                np.testing.assert_array_equal(np.asarray(views[-1]), frame[:, ::-1])

    def test_four_safe_gif_rechecks_are_not_overruled_by_a_trace_score(self):
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        first = np.array([[.02, .55, .43]])
        votes = np.array([[.11, .02, .87]] * 4 + [[.05, .54, .41]])
        with patch.object(screening, "_predict", side_effect=[first, votes]):
            self.assertEqual(screening._check_batch([frame], sequence=True, gif=True), 0)

    def test_gif_strong_frames_and_sustained_risk_still_block(self):
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        for score in ([.91, .05, .04], [.01, .94, .05]):
            with patch.object(screening, "_predict", return_value=np.array([score])) as predict:
                with self.assertRaises(ContentBlocked) as cm:
                    screening._check_batch([frame], sequence=True, gif=True)
                self.assertEqual(cm.exception.reason, "visual_frame")
                predict.assert_called_once()
        for score in ([.52, .09, .39], [.04, .66, .30]):
            with patch.object(screening, "_predict", side_effect=lambda batch: np.array([score]*len(batch))) as predict:
                count = screening._check_batch([frame]*2, sequence=True, gif=True)
                self.assertTrue(screening._enough_evidence(count, 8))
                self.assertEqual(len(predict.call_args.args[0]), 4)

    def test_motion_evidence_thresholds_and_measured_normal_profiles(self):
        self.assertTrue(screening._enough_evidence(2, 8))
        self.assertTrue(screening._enough_evidence(25, 100))
        self.assertFalse(screening._enough_evidence(1, 4))
        self.assertFalse(screening._enough_evidence(24, 100))
        # Worst share from the actual normal anime/food GIFs that were blocked.
        self.assertFalse(screening._enough_evidence(26, 135))
        self.assertFalse(screening._enough_evidence(31, 452))
        self.assertLess(0.878, screening._STRONG_ADULT)
        self.assertLess(0.693, screening._STRONG_GORE)

    def test_frame_view_letterboxes_without_stretching(self):
        from PIL import Image

        view = screening._frame_view(Image.new("RGB", (640, 360), "red"))
        self.assertEqual(view.size, (224, 224))
        self.assertEqual(view.getpixel((112, 0)), (255, 255, 255))
        self.assertEqual(view.getpixel((112, 112)), (255, 0, 0))
        tall = screening._frame_view(Image.new("RGB", (360, 640), "red"))
        self.assertEqual(tall.getpixel((0, 112)), (255, 255, 255))
        self.assertEqual(tall.getpixel((112, 112)), (255, 0, 0))

    def test_large_permalink_numbers(self):
        for kind in ("photo", "video"):
            self.assertEqual(post_id(LINK + "/" + kind + "/27"), "1234")
            self.assertIsNone(post_id(LINK + "/" + kind + "/0"))


class PostPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.event = Event()
        self.event.stop_event = Mock()
        self.cfg = dict(mode="browser", allow_repost=True, groups=["100"], review=True, vision=True)
        self.app = pipeline.Pipeline(SimpleNamespace(get_config=lambda: {}), self.cfg, self.root,
                                     SimpleNamespace, logging.getLogger("policy"), image_type=bytes)
        self.comment = self.enterContext(patch.object(self.app, "_comment"))
        self.plain = encoded(Image.new("RGB", (72, 72), "white"))

    async def run_post(self, post):
        async def read(pid, job, mode, staging):
            (staging / "post.png").write_bytes(self.plain)
            return post
        with patch.object(self.app, "_read", side_effect=read):
            return await self.app.handle(self.event, [LINK])

    def verify_blocked(self, reason=None, kind=None):
        self.assertEqual(self.event.messages, ["你的我不会照做"])
        self.event.stop_event.assert_called_once()
        self.comment.assert_not_awaited()
        remaining = {p.name for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(remaining, {".owned", "status.jsonl"})
        status = next(self.root.rglob("status.jsonl")).read_text(encoding="utf8")
        decision = json.loads(status.splitlines()[-1])
        self.assertEqual(decision["stage"], "blocked")
        if reason:
            self.assertEqual(decision["reason"], reason)
            self.assertEqual(decision.get("kind"), kind)
        self.assertNotIn("submitted", status)
        self.assertNotIn("https:", status)

    async def test_body_block_precedes_fetch(self):
        with patch.object(media, "prepare_image") as fetch:
            post = Post("1234", LINK, "@author", "正常开头" * 1600 + "１８＋", media=[Media((LINK,), kind="photo")])
            self.assertIs(await self.run_post(post), False)
            fetch.assert_not_awaited()
        self.verify_blocked("text")

    async def test_author_and_custom_terms_do_not_leak_between_jobs(self):
        self.cfg["blocked_keywords"] = ["内部样例"]
        post = Post("1234", LINK, "@内部样例", "安全文字")
        self.assertIs(await self.run_post(post), False)
        self.verify_blocked()
        check_text("内部样例")
        async def in_one_job(terms):
            with keyword_policy(terms):
                await asyncio.sleep(0)
                try:
                    await asyncio.to_thread(check_text, "内部样例")
                except ContentBlocked:
                    return False
                return True
        self.assertEqual(await asyncio.gather(in_one_job(["内部样例"]), in_one_job([])), [False, True])

    async def test_reader_block_never_triggers_fallback(self):
        self.cfg["public_embed"] = True
        with patch("tools.plugin_src.browser.fetch_browser", side_effect=ContentBlocked("platform")), \
                patch.object(embed, "read_public") as fallback:
            self.assertIs(await self.app.handle(self.event, [LINK]), False)
            fallback.assert_not_awaited()
        self.verify_blocked("platform")

    async def test_late_warning_from_browser_player_resolution(self):
        post = Post("1234", LINK, "@robot", "hello", source="browser",
                    media=[Media((), i) for i in range(1, 8)])
        data = {"id_str": post.id, "mediaDetails": [LOOP] * 6 + [{**LOOP,"possibly_sensitive":True}]}
        with patch.object(media, "public_session"), patch.object(media, "public_details", return_value=data):
            self.assertIs(await self.run_post(post), False)
        self.verify_blocked()

    async def test_last_image_ocr_prevents_even_first_text_and_video(self):
        post = Post("1234", LINK, "@robot", "hello", media=[Media(("video",))] +
                    [Media(("pic",), i, kind="photo") for i in range(1, 7)])
        async def prepared(post, item, folder, cap):
            dest = folder / "video.mp4"
            dest.write_bytes(b"synthetic")
            return dest
        async def scan(path, kind):
            self.assertFalse(self.event.messages)
            self.assertFalse(list(self.app.store.downloads.rglob("*.mp4")))
            if kind == "video":
                return 42
            return await screening.screen_attachment(path, kind)
        with patch.object(media, "prepare_video", side_effect=prepared), \
                patch.object(media, "prepare_image", side_effect=[self.plain]*5+[encoded(caption("18+"))]), \
                patch.object(pipeline, "screen_attachment", side_effect=scan):
            self.assertIs(await self.run_post(post), False)
        self.verify_blocked()

    async def test_gif_sequence_block_records_only_safe_metadata(self):
        gif = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(gif, "GIF", save_all=True,
            append_images=[Image.new("RGB", (40, 40), "green")], duration=100, loop=0)
        with patch.object(media, "prepare_image", return_value=gif.getvalue()), \
                patch.object(screening, "_predict", side_effect=lambda batch: np.array([[.08, .55, .37]]*len(batch))):
            post = public(LOOP)
            post.author, post.text = "@author", "private-caption"
            self.assertIs(await self.run_post(post), False)
        self.verify_blocked("visual_sequence", "animated_gif")
        status = next(self.root.rglob("status.jsonl")).read_text(encoding="utf8")
        decision = json.loads(status.splitlines()[-1])
        self.assertEqual((decision["frames"], decision["confirmed"]), (2, 2))
        self.assertNotIn("private-caption", status)
        self.assertNotIn("@author", status)

    async def test_last_gif_frame_blocks_and_auto_removes_files(self):
        gif = io.BytesIO()
        final = caption("NSFW")
        Image.new("RGB", final.size, "white").save(gif, "GIF", save_all=True,
            append_images=[final], duration=100, loop=0)
        with patch.object(media, "prepare_image", return_value=gif.getvalue()):
            self.assertIs(await self.run_post(public(LOOP)), False)
        self.verify_blocked("ocr", "animated_gif")

    async def test_no_model_no_delivery(self):
        with patch.object(media, "prepare_image", return_value=self.plain), \
                patch.object(screening, "_model", side_effect=RuntimeError("private error")):
            self.assertIs(await self.run_post(public(PHOTO)), False)
        self.assertEqual(self.event.messages, ["帖子或附件未能完成审核，暂不转发。"])
        self.assertFalse(list(self.root.rglob("*.png")))
        self.comment.assert_not_awaited()

    async def test_missing_api_attachment_never_leaks_caption(self):
        post = api._parse_post("1234", {"data": {"id": "1234", "text": "caption",
            "attachments": {"media_keys": ["missing"]}}})
        self.assertIs(await self.run_post(post), False)
        self.assertEqual(self.event.messages, ["帖子或附件未能完成审核，暂不转发。"])
        self.comment.assert_not_awaited()

    async def test_seventh_player_resolved_and_kept_in_sequence(self):
        post = Post("1234", LINK, "@robot", "", source="browser",
                    media=[Media((), i) for i in range(1, 8)])
        data = {"id_str": post.id, "mediaDetails": [LOOP]*7}
        with patch.object(media, "public_session"), patch.object(media, "public_details", return_value=data):
            await media.resolve_players(post, 0)
        self.assertEqual([m.kind for m in post.media], ["animated_gif"] * 7)
        self.assertTrue(all(m.urls for m in post.media))

    async def test_last_video_frame_rejects_both_video_and_body(self):
        async def prepare(post, item, folder, cap):
            dest = folder / "video.mp4"
            await asyncio.to_thread(subprocess.run, [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:size=128x96:rate=5",
                "-frames:v", "5", "-c:v", "libx264", str(dest)], check=True)
            return dest

        post = Post("1234", LINK, "@robot", "hello", media=[Media(("video",), index=9)])
        with patch.object(media, "prepare_video", side_effect=prepare), \
                patch.object(screening, "_model") as model:
            # Five decoded frames span two classifier batches. Only frame 5 is flagged.
            model.return_value.run.side_effect = [
                [np.array([[.01, .02, .97]] * 4)], [np.array([[.92, .02, .06]])]]
            self.assertIs(await self.run_post(post), False)
            self.assertEqual(model.return_value.run.call_count, 2)
        self.verify_blocked()

    async def test_approved_late_video_is_delivered_and_expires(self):
        async def prepare(post, item, folder, cap):
            dest = folder / "video.mp4"
            dest.write_bytes(b"mock checked bytes")
            return dest
        post = Post("1234", LINK, "@robot", "hello", source="browser",
                    media=[Media(("video",), index=12)])
        with patch.object(media, "prepare_video", side_effect=prepare), \
                patch.object(pipeline, "screen_attachment", return_value=5):
            self.assertIs(await self.run_post(post), True)
        self.assertEqual(len(self.event.messages), 2)
        self.assertEqual(Path(self.event.messages[1].path).parent.name, "v12")
        self.assertEqual(self.app.store.cleanup(time.time() + 7300), 1)
        self.assertFalse(list(self.root.rglob("video.mp4")))

    async def test_images_disabled_does_not_leak_unsafe_link(self):
        self.cfg["send_images"] = False
        with patch.object(media, "prepare_image", return_value=encoded(caption("ELECTION"))):
            self.assertIs(await self.run_post(public(PHOTO)), False)
        self.verify_blocked()

    async def test_twelve_attachments_actual_ffmpeg_and_looping_gifs(self):
        source = self.root / "source.mp4"
        await asyncio.to_thread(subprocess.run, [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=112x80:rate=12",
            "-t", "0.4", "-c:v", "libx264", str(source)], check=True)
        items = []
        for i in range(1, 7):
            items.extend([{**PHOTO, "media_url_https":f"https://pbs.twimg.com/media/T{i}.png"}, LOOP])
        post = public(*items)
        session = MagicMock()
        session.get.side_effect = [response(self.plain) for _ in range(6)]
        seen = []
        async def download(post, item, target, limit, **opts):
            self.assertEqual(self.event.messages, [])
            seen.append(item.index)
            shutil.copyfile(source, target)
        with patch.object(media, "public_session") as http, patch.object(media, "_download", side_effect=download):
            http.return_value.__aenter__.return_value = session
            self.assertIs(await self.run_post(post), True)
        self.assertEqual(seen, list(range(1, 7)))
        self.assertEqual(session.get.call_count, 6)
        self.assertEqual(len(self.event.messages), 13)
        for i, payload in enumerate(self.event.messages[1:]):
            with Image.open(io.BytesIO(payload)) as image:
                self.assertEqual(image.format, "GIF" if i % 2 else "PNG")
                if i % 2:
                    self.assertGreater(image.n_frames, 1)
        self.comment.assert_awaited_once()
        job = next(self.root.rglob("post.json")).parent
        self.assertEqual(len(list(job.glob("image-*"))), 12)
        saved = json.loads((job / "post.json").read_text(encoding="utf8"))
        self.assertEqual((saved["photo_count"], saved["gif_count"]), (6, 6))
        self.assertEqual(self.app.store.cleanup(time.time() + 7300), 1)
        self.assertFalse(job.exists())
