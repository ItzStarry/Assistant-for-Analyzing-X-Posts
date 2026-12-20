"""Regression tests built from X response shapes and local, synthetic video."""
import asyncio
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.plugin_src import browser, embed, media, pipeline
from tools.plugin_src.models import ParseError, PageRefused
from tests.test_pipeline import Event, LINK
from types import SimpleNamespace
import logging

DATA = {
    "__typename":"Tweet", "id_str":"1234", "text":"test https://t.co/ab",
    "user":{"screen_name":"robot"}, "favorite_count":0,
    "mediaDetails":[{"type":"video", "url":"https://t.co/ab",
        "video_info":{"variants":[
            {"content_type":"video/mp4","url":"https://video.twimg.com/post.mp4","bitrate":30}
        ]}}],
}
PROOF = {"url":LINK,"author_url":"https://x.com/robot","type":"rich"}


class LiveRegressions(unittest.IsolatedAsyncioTestCase):
    def test_embed_integrity(self):
        post = embed._public_post("1234", DATA, PROOF)
        self.assertEqual(post.text, "test")
        self.assertEqual(post.likes, 0)
        self.assertEqual([post.views,post.quotes,post.reposts],[None]*3)
        self.assertEqual(len(post.media), 1)
        for changes in ({"id_str":"123"}, {"user":{"screen_name":"robot","protected":True}},
                        {"possibly_sensitive":True}, {"withheld":True}, {"isStaleEdit":True}):
            with self.assertRaises(ParseError):
                embed._public_post("1234", {**DATA, **changes}, PROOF)
        with self.assertRaises(ParseError):
            embed._public_post("1234", DATA, {**PROOF,"url":LINK+"2"})

    async def test_only_document_403_triggers_public_verification(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = dict(groups=["100"], mode="browser",allow_repost=True,send_video=False)
            app = pipeline.Pipeline(None, cfg, Path(td), None, logging.getLogger("test"))
            with patch.object(browser,"fetch_browser",side_effect=PageRefused("403")) as direct, \
                    patch.object(embed,"read_public",return_value=embed._public_post(
                        "1234", {**DATA, "mediaDetails":[]}, PROOF)) as public, \
                    patch.object(browser,"render_card"):
                await app.handle(Event(),[LINK])
                public.assert_not_awaited()
                cfg["public_embed"] = True
                direct.side_effect = ParseError("login")
                await app.handle(Event(),[LINK])
                public.assert_not_awaited()
                direct.side_effect = PageRefused("403")
                event=Event()
                await app.handle(event,[LINK])
                self.assertIn("点赞 0",event.messages[0])
                await app.handle(event,[LINK])
                public.assert_awaited_once()
            stages = [json.loads(s)["stage"] for log in Path(td).rglob("status.jsonl")
                      for s in log.read_text(encoding="utf8").splitlines()]
            self.assertEqual(stages.count("text_submitted"),1)
            self.assertEqual(stages.count("read_error"),2)
            self.assertEqual(app.store.cleanup(9999999999),3)

    async def test_full_range_video_is_converted_to_limited_range(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td)/"full.mp4", Path(td)/"qq.mp4"
            await asyncio.to_thread(subprocess.run,[
                "ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=320x180:rate=25",
                "-f","lavfi","-i","sine=frequency=440","-t","1","-vf","scale=out_range=pc",
                "-pix_fmt","yuvj420p","-color_range","pc","-c:v","libx264","-c:a","aac",str(src)
            ],check=True)
            clip = await media._probe(src)
            self.assertFalse(clip.compatible)
            await media._convert(src, dst, clip, 1024**2)
            result = await media._probe(dst)
            self.assertTrue(result.compatible and result.audio)

    async def test_no_untrusted_proxy(self):
        for port in (-1,True,65536,"http://nonlocal.example"):
            with self.assertRaises(ParseError):
                media.public_session(port)
