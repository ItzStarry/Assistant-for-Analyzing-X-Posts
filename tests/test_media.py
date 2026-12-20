"""Offline media tests. Network calls are replaced with local byte streams."""

import asyncio
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from tools.plugin_src import media as m
from tools.plugin_src.models import Media, ParseError, Post

HIGH = "https://video.twimg.com/ext_tw_video/123/pu/vid/high.mp4?tag=7"
LOW = "https://video.twimg.com/ext_tw_video/123/pu/vid/low.mp4"


def post_of(*items):
    return Post("123", "https://x.com/a/status/123", "a", "Text", media=list(items))


def response(*chunks, status=200, length=None):
    async def stream(_):
        for piece in chunks:
            yield piece

    cm = MagicMock()
    cm.__aenter__.return_value = cm
    cm.status, cm.content_length = status, length
    cm.content.iter_chunked = stream
    return cm


class DownloadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        session = patch.object(m.aiohttp, "ClientSession")
        self.http = MagicMock()
        session.start().return_value.__aenter__.return_value = self.http
        self.addCleanup(session.stop)

    async def prepare(self, source, size=1000):
        media = Media((source,))
        return await m.prepare_video(post_of(media), media, self.job, size)

    async def test_disallow_other_hosts_and_non_mp4(self):
        for invalid in (
            "http://video.twimg.com/file.mp4",
            "https://127.0.0.1/x.mp4",
            "https://video.twimg.com.invalid/file.mp4",
            "https://evil@video.twimg.com/test.mp4",
            "https://video.twimg.com:8080/test.mp4",
            "https://video.twimg.com/x.m3u8?test=.mp4",
            "https://video.twimg.com/\nvideo.mp4",
            "file:///tmp/x.mp4",
        ):
            with self.subTest(url=invalid), self.assertRaises(ParseError):
                await self.prepare(invalid)
        self.http.get.assert_not_called()

    async def test_dns_refuses_private_and_mixed_answers(self):
        with patch.object(aiohttp.ThreadedResolver, "resolve", new_callable=AsyncMock) as resolve:
            resolver = m._PublicResolver()
            for bad in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "::ffff:127.0.0.1", "ff02::1"):
                resolve.return_value = [{"host": "1.1.1.1"}, {"host": bad}]
                with self.subTest(ip=bad), self.assertRaises(ParseError):
                    await resolver.resolve("video.twimg.com", 443)
            resolve.return_value = [{"host": "1.1.1.1"}]
            self.assertEqual(await resolver.resolve("video.twimg.com", 443), resolve.return_value)

    async def test_choose_highest_fit_or_smallest_oversized(self):
        for high, low, expected in ((90, 80, HIGH), (120, 80, LOW), (120, 110, LOW)):
            self.http.head.side_effect = [response(length=high), response(length=low)]
            chosen = await m._select_url(self.http, (HIGH, LOW), 100)
            self.assertEqual(str(chosen), expected)
            self.assertFalse(self.http.head.call_args.kwargs["allow_redirects"])

    async def test_redirect_incomplete_oversized_and_html_are_cleaned(self):
        for bad in (
            response(status=302), response(length=101), response(b"a" * 80, b"b" * 21),
            response(b"short", length=80), response(b"<html>Log in</html>"),
        ):
            self.http.get.return_value = bad
            with patch.object(m, "_DOWNLOAD_LIMIT", 100), self.assertRaises(ParseError):
                await self.prepare(HIGH)
            self.assertFalse(self.http.get.call_args.kwargs["allow_redirects"])
            self.assertEqual(list(self.job.iterdir()), [])

    async def test_no_raw_errors_and_propagate_cancellation(self):
        self.http.get.side_effect = OSError("SECRET URL")
        with self.assertRaises(ParseError) as exc:
            await self.prepare(HIGH)
        self.assertNotIn("SECRET", str(exc.exception))
        self.http.get.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await self.prepare(HIGH)

    async def test_existing_job_data_is_not_replaced(self):
        existing = self.job / "source.part"
        existing.write_bytes(b"existing")
        with self.assertRaises(ParseError):
            await self.prepare(HIGH)
        self.http.get.assert_not_called()
        self.assertEqual(existing.read_bytes(), b"existing")

    async def test_main_video_order_with_photo_and_quote(self):
        def video(url):
            return {"type": "video", "video_info": {"variants": [
                {"content_type": "video/mp4", "url": url, "bitrate": 300},
                {"content_type": "application/x-mpegURL", "url": "bad"},
            ]}}

        post = post_of(Media((), 1), Media((), 2))
        data = {
            "id_str": "123",
            "mediaDetails": [{"type": "photo"}, video(HIGH), video(LOW)],
            "quoted_tweet": {"mediaDetails": [video(HIGH)]},
        }
        self.http.get.return_value = response(json.dumps(data).encode())
        self.assertEqual(await m._web_urls(self.http, post, 2), (LOW,))
        args, kwargs = self.http.get.call_args
        self.assertEqual(args, ("https://cdn.syndication.twimg.com/tweet-result",))
        self.assertEqual(kwargs["params"]["id"], post.id)
        self.assertFalse(kwargs["allow_redirects"])
        for changes in (
            {"id_str": "999"}, {"mediaDetails": []}, {"mediaDetails": [video(LOW)]},
            {"user": {"protected": True}}, {"retweeted_status": {"id": "1"}},
            {"mediaDetails": [dict(video(HIGH), source_status_id=999), video(LOW)]},
        ):
            with self.assertRaises(ParseError):
                m._main_urls({**data, **changes}, post, 1)
        post.id = "123/../../other"
        self.http.get.reset_mock()
        with self.assertRaises(ParseError):
            await m.prepare_video(post, post.media[0], self.job, 100)
        self.http.get.assert_not_called()

    async def test_stop_subprocess_when_cancelled(self):
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        stopped = threading.Event()

        def wait():
            loop.call_soon_threadsafe(started.set)
            stopped.wait(timeout=5)
            return b"", None

        with patch.object(subprocess, "Popen") as popen:
            proc = popen.return_value
            proc.communicate.side_effect = wait
            proc.kill.side_effect = stopped.set
            task = asyncio.create_task(m._run("ffmpeg", timeout=8))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            proc.kill.assert_called_once_with()
            self.assertTrue(stopped.is_set())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class LocalVideoTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="视频 test ")
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.src = self.job / "test.mp4"

    async def build(self, video, audio, codec="libx264", duration=2):
        args = []
        if video:
            args += ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25"]
        if audio:
            args += ["-f", "lavfi", "-i", "sine=frequency=440"]
        if video:
            args += ["-c:v", codec, "-pix_fmt", "yuv420p", "-threads", "2"]
        if audio:
            args += ["-c:a", "aac"]
        await asyncio.to_thread(
            subprocess.run, ["ffmpeg", "-nostdin", "-v", "error", *args,
                             "-t", str(duration), self.src],
            check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    async def prepare(self, limit=35 * 1024**2):
        async def download(post, media, target, max_bytes):
            shutil.copyfile(self.src, target)

        media = Media((HIGH,))
        with patch.object(m, "_download", download):
            return await m.prepare_video(post_of(media), media, self.job, limit)

    async def test_h264_aac_remux_and_sample(self):
        await self.build(True, True)
        data = self.src.read_bytes()
        media = Media((HIGH,))
        with patch.object(m.aiohttp, "ClientSession") as session:
            http = MagicMock()
            session.return_value.__aenter__.return_value = http
            http.get.return_value = response(data[:100], data[100:], length=len(data))
            ready = await m.prepare_video(post_of(media), media, self.job, 35 * 1024**2)
            self.assertEqual(str(http.get.call_args.args[0]), HIGH)
            self.assertFalse(http.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(ready.name, "video.mp4")
        self.assertEqual(sorted(p.name for p in self.job.iterdir()), ["test.mp4", "video.mp4"])
        self.assertEqual(await m._probe(ready), m._Clip(2, True, True))
        frames = await m.sample_frames(ready, self.job)
        self.assertEqual(len(frames), 1)
        width = await m._run(
            "ffprobe", "-show_entries", "stream=width", "-of", "csv=p=0", frames[0], timeout=5,
        )
        self.assertEqual(width.strip(), b"640")

    async def test_silent_transcode_and_compress(self):
        await self.build(True, False, codec="mpeg4", duration=4)
        limit = 230 * 1024
        self.assertGreater(self.src.stat().st_size, limit)
        ready = await self.prepare(limit)
        self.assertLessEqual(ready.stat().st_size, limit)
        self.assertEqual(await m._probe(ready), m._Clip(4, False, True))
        self.assertEqual(len(await m.sample_frames(ready, self.job)), 2)

    async def test_audio_only_rejected(self):
        await self.build(False, True)
        with self.assertRaises(ParseError):
            await self.prepare()
        self.assertEqual(list(self.job.iterdir()), [self.src])

    async def test_impossible_bitrate_rejected(self):
        await self.build(True, True)
        with self.assertRaises(ParseError):
            await self.prepare(limit=128)
        self.assertEqual(list(self.job.iterdir()), [self.src])
