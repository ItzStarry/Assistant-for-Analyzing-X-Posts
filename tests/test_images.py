"""Exercise actual image and animated GIF payloads without external requests."""
import io
import json
import logging
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from tools.plugin_src import api, embed, media, pipeline
from tools.plugin_src.models import Media, ParseError, Post
from tests.test_media import response
from tests.test_pipeline import Event, LINK
from tests.test_live_regressions import PROOF, DATA

PIC = "https://pbs.twimg.com/media/Test_A1?format=png&name=large"
GIF = "https://video.twimg.com/tweet_video/loop.mp4"
PHOTO = {"type": "photo", "media_url_https": PIC}
LOOP = {"type": "animated_gif", "video_info": {"variants": [
    {"content_type": "video/mp4", "url": GIF}]}}


def public(*items):
    return embed._public_post("1234", {**DATA, "text": "", "mediaDetails": list(items)}, PROOF)


class ImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = dict(mode="browser", channel="chromium", groups=["100"],
                        allow_repost=True, send_video=False)
        self.app = pipeline.Pipeline(None, self.cfg, self.root, None, logging.getLogger("sample"),
                                     image_type=lambda raw: ("image", raw))
        out = io.BytesIO()
        Image.new("RGB", (24, 24), "red").save(out, "PNG")
        self.png = out.getvalue()

    async def send(self, post):
        event = Event()
        with patch.object(self.app, "_read", return_value=post):
            await self.app.handle(event, [LINK])
        return event.messages

    def test_api_photo_only_and_mixed_order(self):
        body = {"data":{"id":"1234", "attachments":{"media_keys":["pic"]}},
                "includes":{"media":[{"type":"animated_gif", "media_key":"gif",
                                      "variants":LOOP["video_info"]["variants"]},
                                     {"type":"photo", "media_key":"pic","url":PIC}]}}
        self.assertIn("url", api._QUERY["media.fields"].split(","))
        self.assertEqual(api._parse_post("1234", body).media, [Media((PIC,), kind="photo")])
        body["data"]["attachments"]["media_keys"].append("gif")
        for post in (api._parse_post("1234", body), public(PHOTO, LOOP)):
            self.assertEqual([m.kind for m in post.media], ["photo", "animated_gif"])

    async def test_photos_without_text(self):
        reduced = embed._public_post("1234", {**DATA, "text": "", "mediaDetails": [],
                                             "photos": [{"url": PIC}]}, PROOF)
        self.assertEqual(reduced.media, [Media((PIC,), kind="photo")])
        post = public(PHOTO, {**PHOTO,"media_url_https":PIC.replace("A1","B2")})
        session = MagicMock()
        session.get.side_effect = [response(self.png), response(self.png)]
        with patch.object(media, "public_session") as http:
            http.return_value.__aenter__.return_value = session
            messages = await self.send(post)
        self.assertIn("图片帖", messages[0])
        self.assertEqual(messages[1:], [("image", self.png)] * 2)
        self.assertEqual([call.args[0] for call in session.get.call_args_list],
                         [m.urls[0] for m in post.media])
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])

    async def test_real_gif_is_a_looping_image_even_with_video_enabled(self):
        self.cfg["send_video"] = True
        source = self.root / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=160x100:rate=16", "-t", "1", "-c:v", "libx264",
                        str(source)], check=True)

        async def download(post, item, target, limit, **opts):
            shutil.copyfile(source, target)

        with patch.object(media, "_download", side_effect=download), patch.object(
                self.app, "_video") as video:
            messages = await self.send(public(LOOP))
            video.assert_not_awaited()
        self.assertIn("GIF", messages[0])
        kind, raw = messages[1]
        self.assertEqual(kind, "image")
        with Image.open(io.BytesIO(raw)) as gif:
            self.assertEqual(gif.format, "GIF")
            self.assertEqual(gif.info["loop"], 0)
            self.assertGreater(gif.n_frames, 1)
            gif.seek(gif.n_frames - 1)
            gif.load()
        saved = json.loads(next(self.root.rglob("post.json")).read_text(encoding="utf8"))
        self.assertEqual((saved["gif_count"], saved["video_count"]), (1, 0))

    async def test_gif_failure_does_not_become_video_or_leak_the_next_photo(self):
        self.cfg["send_video"] = True
        post = public(LOOP, PHOTO)
        with patch.object(media, "prepare_image", side_effect=[ParseError("bad GIF"), self.png]) as fetch, \
                patch.object(self.app, "_video") as video:
            messages = await self.send(post)
        self.assertEqual(messages, ["帖子或附件未能完成审核，暂不转发。"])
        self.assertEqual(fetch.await_count, 2)
        video.assert_not_awaited()

    async def test_blob_player_classified_before_delivery(self):
        post = Post("1234", LINK, "@robot", "", media=[Media(())], source="browser")
        with patch.object(media, "public_session"), patch.object(media, "public_details",
                return_value={**DATA, "mediaDetails":[LOOP]}):
            await media.resolve_players(post, 0)
        self.assertEqual(post.media[0], Media((GIF,), kind="animated_gif"))

    async def test_disabled_images(self):
        self.cfg.update(send_images=False, send_video=True)
        with patch.object(media, "prepare_image", return_value=self.png) as image, \
                patch.object(self.app, "_video") as video:
            self.assertEqual(len(await self.send(public(PHOTO))), 1)
            image.assert_awaited_once()
            video.assert_not_awaited()

    async def test_reject_foreign_and_invalid_images(self):
        for bad in ("http://pbs.twimg.com/media/x.jpg","https://pbs.twimg.com.evil/media/x",
                    "https://pbs.twimg.com/profile_images/123/x.png","https://pbs.twimg.com/media/../x"):
            self.assertFalse(media._valid_photo(bad))
        with self.assertRaises(ParseError):
            public({**PHOTO, "source_status_id_str":"777"})
        session = MagicMock()
        session.get.side_effect = [response(b"bad"), response(status=302),response(length=20_000_000)]
        with patch.object(media, "public_session") as http:
            http.return_value.__aenter__.return_value = session
            post = public(PHOTO)
            for _ in range(3):
                with self.assertRaises((ParseError, OSError)):
                    await media.prepare_image(post, post.media[0])
