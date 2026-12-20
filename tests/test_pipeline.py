"""Offline group-to-delivery checks. No X, QQ or model traffic."""
import asyncio
import base64
import json
import logging
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tools.plugin_src import api, browser, media, pipeline
from tools.plugin_src.delivery import transport
from tools.plugin_src.links import extract_ids, post_id
from tools.plugin_src.models import Media, ParseError, Post
from tools.plugin_src.storage import Store

LINK = "https://x.com/robot/status/1234"


class Text(str):
    def use_t2i(self, enabled):
        assert not enabled
        return self

    def use_markdown(self, enabled):
        assert not enabled
        return self


class Event:
    unified_msg_origin = "test:GroupMessage:1_100"
    group = "100"
    sender = "1"

    def __init__(self):
        self.messages = []

    def get_group_id(self):
        return self.group

    def get_platform_id(self):
        return "test"

    def get_platform_name(self):
        return "aiocqhttp"

    def get_sender_id(self):
        return self.sender

    def get_self_id(self):
        return "999"

    def plain_result(self, text):
        return Text(text)

    def chain_result(self, items):
        return items[0]

    async def send(self, msg):
        self.messages.append(msg)


class UnitTests(unittest.TestCase):
    def test_urls(self):
        self.assertEqual(extract_ids([
            "看（https://mobile.twitter.com/b/status/1234/video/1?x=2）",
            LINK, {"meta": {"news": {"jumpUrl": "https://x.com/i/web/status/33"}}},
            "https://x.com/r/status/56/photo/4 https://x.com/u/status/999",
        ]), ["1234", "33", "56"])
        for url in ("https://x.com.example/a/status/1", "https://x.com@evil.test/abc/status/3",
                    "https://x.com:88/abc/status/12", "https://t.co/zz", LINK + "xyz",
                    "https://evil.com/?u=" + LINK, "https://x.com/a", "https://x.com/i/status/0"):
            self.assertIsNone(post_id(url))
            self.assertEqual(extract_ids([url]), [])
        self.assertEqual(extract_ids([{"description": LINK}]), [])

    def test_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td))
            with store.new("12") as job:
                nested = job.public / "v1"
                nested.mkdir()
                (nested / "video.mp4").write_bytes(b"x")
                (job.private / "frame-1.jpg").touch()
                self.assertEqual(store.cleanup(time.time() + 9000), 0)
            with store.new("13") as keep:
                (keep.private / "unknown.notes").touch()
            self.assertEqual(store.cleanup(time.time() + 7100), 0)
            self.assertEqual(store.cleanup(time.time() + 7300), 1)
            self.assertFalse(job.public.exists() or job.private.exists())
            self.assertTrue((keep.private / "unknown.notes").exists())

    def test_video_paths(self):
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "folder"
            sub.mkdir()
            mp4 = sub / "video.mp4"
            mp4.write_bytes(b"abcd")
            self.assertEqual(transport(mp4, sub, False, True), str(mp4.resolve()))
            self.assertEqual(transport(mp4, sub, False, False), "base64://YWJjZA==")
            (Path(td) / "other").mkdir()
            with self.assertRaises(ValueError):
                transport(mp4, Path(td) / "other", True, False)
            with patch("tools.plugin_src.delivery.SMALL_LIMIT", 3):
                self.assertEqual(transport(mp4, Path(td), True, False), "/waylay-x/folder/video.mp4")
                with self.assertRaises(ParseError):
                    transport(mp4, sub, False, False)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.event = Event()
        self.config = {"mode": "api", "groups": ["100"], "allow_repost": True,
                       "channel": "chromium"}
        self.context = SimpleNamespace(
            get_config=Mock(return_value={}),
            conversation_manager=SimpleNamespace(
                get_curr_conversation_id=AsyncMock(return_value="conv"),
                get_conversation=AsyncMock(return_value=SimpleNamespace(persona_id="current")),
            ),
            persona_manager=SimpleNamespace(resolve_selected_persona=AsyncMock(
                return_value=("active", {"prompt": "活泼"}, None, False))),
            get_current_chat_provider_id=AsyncMock(return_value="active-model"),
            llm_generate=AsyncMock(return_value=SimpleNamespace(
                role="assistant", completion_text="这步子够稳的。")),
        )
        self.app = pipeline.Pipeline(self.context, self.config, self.root,
                                     SimpleNamespace, logging.getLogger("test.x"))
        self.post = Post("1234", LINK, "@robot", "越障演示", 0, 25, 6, None)

    async def share(self):
        await self.app.handle(self.event, [LINK])

    async def test_default_closed_and_no_paid_fallback(self):
        with patch.object(api, "fetch_post") as fetch, patch.object(browser, "fetch_browser") as read:
            self.config["groups"] = []
            await self.share()
            self.config.update(groups=[100], platform_id="other")
            await self.share()
            self.config["platform_id"] = ""
            self.event.sender = "999"
            await self.share()
            self.assertFalse(self.event.messages)
            self.event.sender = "1"
            self.config["allow_repost"] = False
            await self.share()
            self.assertEqual(self.event.messages, ["已识别 X 帖子 ID 1234"])
            fetch.assert_not_called()
            read.assert_not_called()

    async def test_concurrent_dedup_and_group_isolation(self):
        self.config.update(mode="browser", groups=["100", "200"])
        async def read(*args):
            await asyncio.sleep(.02)
            return self.post
        with patch.object(browser, "fetch_browser", side_effect=read) as load:
            await asyncio.gather(self.share(), self.share(), self.share())
            self.event.sender = "2"
            await self.share()
            self.assertEqual(load.await_count, 1)
            self.event.group = "200"
            await self.share()
            self.assertEqual(load.await_count, 2)

    async def test_browser_failure_no_api_or_exception_leak(self):
        self.config["mode"] = "browser"
        with patch.object(browser, "fetch_browser", side_effect=ValueError("SECRET")), \
                patch.object(api, "fetch_post") as paid:
            await self.share()
            paid.assert_not_called()
            self.assertEqual(len(self.event.messages), 1)
            self.assertNotIn("SECRET", self.event.messages[0])
            self.assertNotIn("/status/", self.event.messages[0])

    async def test_wrong_identity_no_post(self):
        self.post.url = "https://x.com/b/status/999"
        with patch.object(api, "fetch_post", return_value=self.post), \
                patch.object(browser, "render_card"):
            await self.share()
        self.assertNotIn("越障", self.event.messages[0])
        self.assertFalse(list(self.root.rglob("post.json")))

    async def test_incomplete_inspection_prevents_forwarding_other_videos(self):
        self.config.update(review=True)
        self.post.media = [Media((), 1), Media((), 2)]
        self.context.llm_generate.side_effect = TimeoutError
        async def prepare(post, item, folder, cap):
            if item.index == 1:
                raise ParseError("附件不可用")
            video = folder / "video.mp4"
            video.write_bytes(b"video")
            return video
        with patch.object(api, "fetch_post", return_value=self.post), \
                patch.object(browser, "render_card", side_effect=TimeoutError), \
                patch.object(media, "prepare_video", side_effect=prepare) as prep, \
                patch.object(pipeline, "screen_attachment", return_value=3) as scan:
            await self.share()
        self.assertEqual(prep.await_count, 2)
        scan.assert_awaited_once()
        self.assertEqual(self.event.messages, ["帖子或附件未能完成审核，暂不转发。"])
        self.assertFalse(list(self.root.rglob("*.mp4")))
        self.context.llm_generate.assert_not_awaited()

    async def test_disabled_persona(self):
        self.config.update(mode="browser", review=True)
        self.context.persona_manager.resolve_selected_persona.return_value = (None, None, None, False)
        with patch.object(browser, "fetch_browser", return_value=self.post):
            await self.share()
        self.assertEqual(len(self.event.messages), 1)
        self.context.llm_generate.assert_not_awaited()

    async def test_real_card_mp4_frames_and_review_with_offline_boundaries(self):
        self.config.update(review=True, vision=True)
        sample = self.root / "clip.mp4"
        await asyncio.to_thread(subprocess.run, [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "testsrc2=size=320x180:rate=25", "-t", "2", "-c:v", "libx264", str(sample),
        ], check=True)
        self.post.media = [Media(("https://video.twimg.com/x.mp4?private=1",))]
        async def source(post, item, target, cap):
            shutil.copyfile(sample, target)
        with patch.object(api, "fetch_post", return_value=self.post), \
                patch.object(media, "_download", side_effect=source):
            await self.share()
        text, video, short = self.event.messages
        self.assertIn("越障演示", text)
        self.assertIn(b"ftyp", base64.b64decode(video.file.removeprefix("base64://"))[:20])
        self.assertEqual(short, "这步子够稳的。")
        record = next(self.root.rglob("post.json"))
        raw = record.read_text(encoding="utf-8")
        self.assertEqual(json.loads(raw)["id"], "1234")
        self.assertNotIn("private=1", raw)
        self.assertTrue((record.parent / "card.png").is_file())
        args = self.context.llm_generate.await_args.kwargs
        self.assertEqual(args["chat_provider_id"], "active-model")
        self.assertIn("活泼", args["system_prompt"])
        self.assertNotIn("tools", args)
        self.assertTrue(1 <= len(args["image_urls"]) <= 6)
        self.assertTrue(all(Path(p).parent == record.parent for p in args["image_urls"]))
        self.assertEqual(self.app.store.cleanup(time.time() + 7300), 1)
