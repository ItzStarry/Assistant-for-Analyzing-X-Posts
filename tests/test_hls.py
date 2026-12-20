"""Synthetic local HLS playlists. All HTTP interactions use a test double."""
import asyncio
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from tools.plugin_src import api, hls, media
from tools.plugin_src.models import Media, ParseError, Post

URL = "https://video.twimg.com/root/list.m3u8"


class TestHLS(unittest.IsolatedAsyncioTestCase):
    def test_api_hls(self):
        data = {"data": {"id":"42","attachments":{"media_keys":["m"]}},
                "includes":{"media":[{"type":"video","media_key":"m",
                              "variants":[{"content_type":"application/x-mpegURL", "url":URL}]}]}}
        self.assertEqual(api._parse_post("42", data).media, [Media((), 1, URL)])

    def test_urls(self):
        for path in ("//evil.test/s.ts", "file:///a.ts", "https://evil.test/b.m4s",
                     "http://video.twimg.com/a.ts", "/x.ts#file", "../secret.txt"):
            with self.assertRaises(ParseError):
                hls._segments(["#EXTM3U", path, "#EXT-X-ENDLIST"], URL)
        with self.assertRaises(ParseError):
            hls._segments(["#EXTM3U", "live.ts"], URL)
        with self.assertRaises(ParseError):
            hls._tracks(["#EXTM3U","#EXT-X-STREAM-INF:BANDWIDTH=1","//x.net/list.m3u8"], URL)

    def test_audio_selection(self):
        tracks = hls._tracks([
            '#EXTM3U', '#EXT-X-STREAM-INF:BANDWIDTH=123,AUDIO="g"', 'low.m3u8',
            '#EXT-X-STREAM-INF:BANDWIDTH=321,AUDIO="g"', 'hi.m3u8',
            '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="g",URI="sound.m3u8",DEFAULT=YES',
        ], URL)
        self.assertEqual(tracks, [URL.replace("list", "hi"), URL.replace("list", "sound")])

    async def test_no_encrypted_input(self):
        async def parts(*args):
            yield b'#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI="private"\na.ts\n#EXT-X-ENDLIST'
        with patch.object(hls, "_parts", parts), self.assertRaises(ParseError):
            await hls._playlist(None, URL)

    async def test_local_fmp4_and_mpegts(self):
        for kind in ("fmp4", "mpegts"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                await asyncio.to_thread(subprocess.run, [
                    "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=25", "-f", "lavfi", "-i", "sine=frequency=440",
                    "-t", "2", "-g", "25", "-c:v", "libx264", "-c:a", "aac", "-f", "hls",
                    "-hls_segment_type",kind,"-hls_time","1","-hls_list_size","0","list.m3u8"
                ], cwd=root, check=True)

                async def from_disk(session, url, remaining):
                    path = root / Path(urlsplit(str(url)).path).name
                    self.assertLessEqual(path.stat().st_size, remaining)
                    yield path.read_bytes()

                post = Post("42","https://x.com/a/status/42","a","sample",media=[Media((), 1, URL)])
                with patch.object(hls, "_parts", from_disk):
                    result = await media.prepare_video(post, post.media[0], root, 1024**2)
                info = json.loads(subprocess.check_output(
                    ["ffprobe","-v","error","-show_streams","-of","json",str(result)]
                ))
                self.assertEqual([s["codec_name"] for s in info["streams"]], ["h264", "aac"])
                self.assertFalse(list(root.glob("*.part")))
