"""Offline tests only. The client constructor is mocked for every test."""
import json
import unittest
from unittest.mock import MagicMock, patch

import aiohttp

from tools.plugin_src import api
from tools.plugin_src.api import fetch_post
from tools.plugin_src.models import ContentBlocked, Media, ParseError

TOKEN = "test-only-bearer"
ID = "9876543210987654321"
POST = {"data": {"id": ID, "text": "授权测试帖"}}
LOW = "https://video.twimg.com/video/low.mp4"
HIGH = "https://video.twimg.com/video/hi.mp4?tag=1"
OTHER = "https://video.twimg.com/other.mp4"


def video(key, *urls):
    return {"type": "video", "media_key": key, "variants": [
        {"url": url, "content_type": "video/mp4", "bit_rate": i * 100}
        for i, url in enumerate(urls, 1)
    ]}


class ApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.start = self.enterContext(patch.object(api.aiohttp, "ClientSession"))
        self.session = MagicMock()
        self.start.return_value.__aenter__.return_value = self.session
        self.enterContext(patch.dict(api._backoff, clear=True))

    def respond(self, body, *, status=200, headers=None, length=None):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        response = MagicMock(status=status, headers=headers or {}, content_length=length)

        async def stream(size):
            for pos in range(0, len(raw), size):
                yield raw[pos:pos + size]

        response.content.iter_chunked.side_effect = stream
        self.session.get.return_value.__aenter__.return_value = response

    async def test_main_post_only_and_mp4_variants(self):
        first = video("a", LOW, LOW, HIGH, "https://video.twimg.com.evil.test/v.mp4",
                      "https://video.twimg.com@elsewhere.test/v.mp4", "http://video.twimg.com/v.mp4")
        first["variants"].append({"content_type": "application/x-mpegURL", "url": OTHER})
        self.respond({
            "data": {
                "id": ID, "author_id": "9", "text": "预览", "note_tweet": {"text": "长帖全文"},
                "created_at": "2026-01-01T00:00:00Z",
                "attachments": {"media_keys": ["pic", "a", "b", "b"]},
                "public_metrics": {"impression_count": 90, "like_count": 0,
                                   "retweet_count": 4, "quote_count": 2, "view_count": 888},
            },
            "includes": {
                "users": [{"id": "1", "username": "wrong"},
                          {"id": "9", "name": "作者", "username": "Alice"}],
                "media": [video("quoted", HIGH), video("b", OTHER),
                          {"type": "photo", "media_key": "pic"}, first],
            },
            "errors": [{"detail": "unrelated expansion failed"}],
        })
        post = await fetch_post(ID, TOKEN)
        self.assertEqual(post.text, "长帖全文")
        self.assertEqual(post.author, "作者 (@Alice)")
        self.assertEqual(post.url, f"https://x.com/Alice/status/{ID}")
        self.assertEqual(post.created_at, "2026-01-01T00:00:00Z")
        self.assertEqual((post.views, post.likes, post.reposts, post.quotes), (90, 0, 4, 2))
        self.assertEqual(post.media, [Media((HIGH, LOW), 1), Media((OTHER,), 2)])
        args, options = self.session.get.call_args
        self.assertEqual(args, (f"https://api.x.com/2/tweets/{ID}",))
        self.assertFalse(options["allow_redirects"])
        self.assertEqual(options["headers"]["Authorization"], f"Bearer {TOKEN}")
        self.assertNotIn(TOKEN, str(options["params"]))
        self.assertIn("public_metrics", options["params"]["tweet.fields"])
        self.assertIn("variants", options["params"]["media.fields"])
        self.assertIn("possibly_sensitive", options["params"]["tweet.fields"].split(","))
        self.assertIn("alt_text", options["params"]["media.fields"].split(","))
        self.assertLessEqual(self.start.call_args.kwargs["timeout"].total, 20)

    async def test_api_checks_main_post_author_and_long_text(self):
        for fields in ({"possibly_sensitive": True}, {"text": "18+"},
                       {"note_tweet": {"text": "18+"}}, {"note_post": {"text": "18+"}},
                       {"text": "18+", "note_tweet": {"text": "sample"}}):
            with self.subTest(fields=fields):
                self.respond({"data": {"id": ID, "text": "sample", **fields}})
                with self.assertRaises(ContentBlocked):
                    await fetch_post(ID, TOKEN)
        self.respond({"data": {"id": ID, "text": "sample", "author_id": "1"},
                      "includes": {"users": [{"id":"1", "username":"Alice", "name":"18+"}]}})
        with self.assertRaises(ContentBlocked):
            await fetch_post(ID, TOKEN)

    async def test_api_many_photos_and_gifs_check_last_caption(self):
        items = []
        for n in range(6):
            items.append({"type":"photo", "media_key":f"p{n}",
                          "url":f"https://pbs.twimg.com/media/Sample_{n}.jpg"})
            items.append({**video(f"g{n}", HIGH), "type":"animated_gif"})
        body = {"data": {"id":ID, "attachments":{"media_keys":[m["media_key"] for m in items]}},
                "includes": {"media":[{"media_key":"quoted","alt_text":"18+"}, *reversed(items)]}}
        self.respond(body)
        post = await fetch_post(ID, TOKEN)
        self.assertEqual([(m.index, m.kind) for m in post.media],
                         [(n, kind) for n in range(1, 7) for kind in ("photo", "animated_gif")])
        items[-1]["alt_text"] = "18+"
        self.respond(body)
        with self.assertRaises(ContentBlocked):
            await fetch_post(ID, TOKEN)

    async def test_partial_data_does_not_borrow_unknown_author_media_or_counts(self):
        self.respond({
            "data": {"id": ID, "note_post": {"text": "全文"},
                     "public_metrics": {"like_count": False, "retweet_count": -1}},
            "includes": {"users": [{"id": "8", "username": "wrong"}],
                         "media": [video("other", OTHER)]},
            "errors": [{"detail": "private error detail"}],
        })
        post = await fetch_post(ID, TOKEN)
        self.assertEqual(post.text, "全文")
        self.assertEqual(post.author, "未知作者")
        self.assertEqual(post.url, f"https://x.com/i/web/status/{ID}")
        self.assertEqual(post.media, [])
        self.assertEqual((post.views, post.likes, post.reposts, post.quotes), (None,) * 4)

    async def test_video_only_and_unavailable_variants(self):
        self.respond({
            "data": {"id": ID, "attachments": {"media_keys": ["no_mp4", "play"]}},
            "includes": {"media": [video("no_mp4"), video("play", HIGH)]},
        })
        post = await fetch_post(ID, TOKEN)
        self.assertEqual(post.media, [Media((HIGH,), 2)])

    async def test_invalid_input_never_opens_a_session(self):
        for value in ("", "01", "123\n", "-3", "９９", "1" * 20, "1?x", 5, None):
            with self.subTest(value=value), self.assertRaises(ParseError):
                await fetch_post(value, TOKEN)
        for token in ("", " ", None, TOKEN + "\r\nbad"):
            with self.assertRaises(ParseError):
                await fetch_post(ID, token)
        self.start.assert_not_called()

    async def test_missing_wrong_withheld_or_protected_data(self):
        for body in (
            b"not json", [], {"errors": [{"detail": TOKEN}]},
            {"data": {"id": "33", "text": "other"}},
            {"data": {"id": ID, "text": "hidden", "withheld": {"country_codes": ["FR"]}}},
            {"data": {"id": ID, "text": "private", "author_id": "3"},
             "includes": {"users": [{"id": "3", "protected": True}]}},
        ):
            self.respond(body)
            with self.assertRaises(ParseError) as caught:
                await fetch_post(ID, TOKEN)
            self.assertNotIn(TOKEN, str(caught.exception))

    async def test_size_limit_checks_both_stream_and_content_length(self):
        with patch.object(api, "_MAX_BODY", 65536):
            self.respond(POST, length=65537)
            with self.assertRaisesRegex(ParseError, "过大"):
                await fetch_post(ID, TOKEN)
            self.respond(b" " * 65536 + json.dumps(POST).encode())
            with self.assertRaisesRegex(ParseError, "过大"):
                await fetch_post(ID, TOKEN)

    async def test_status_and_network_errors_are_sanitized(self):
        for status in (301, 400, 401, 402, 403, 404, 500):
            self.respond({"detail": TOKEN}, status=status)
            with self.subTest(status=status):
                with self.assertRaises(ParseError) as caught:
                    await fetch_post(ID, TOKEN)
                self.assertNotIn(TOKEN, str(caught.exception))
        for exc in (aiohttp.ClientConnectionError(TOKEN), TimeoutError(TOKEN)):
            self.session.get.side_effect = exc
            with self.assertRaises(ParseError) as caught:
                await fetch_post(ID, TOKEN)
            self.assertNotIn(TOKEN, str(caught.exception))

    async def test_backoff_is_per_token_and_expires_without_paid_retries(self):
        self.respond(b"upstream", status=429, headers={"Retry-After": "15"})
        with patch.object(api, "time") as clock:
            clock.monotonic.return_value = 100
            with self.assertRaisesRegex(ParseError, "15 秒"):
                await fetch_post(ID, TOKEN)
            self.respond(POST)
            clock.monotonic.return_value = 103
            with self.assertRaisesRegex(ParseError, "12 秒"):
                await fetch_post("78", TOKEN)
            self.assertEqual(self.session.get.call_count, 1)
            self.assertEqual((await fetch_post(ID, "second-token")).id, ID)
            clock.monotonic.return_value = 115
            self.assertEqual((await fetch_post(ID, TOKEN)).id, ID)

    async def test_reset_header_and_usage_cap(self):
        self.respond({}, status=429, headers={"x-rate-limit-reset": "1012"})
        with patch.object(api, "time") as clock:
            clock.monotonic.return_value = 100
            clock.time.return_value = 1000
            with self.assertRaisesRegex(ParseError, "12 秒"):
                await fetch_post(ID, TOKEN)
            self.respond({"type": "https://api.x.com/2/problems/usage-capped"}, status=429)
            with self.assertRaisesRegex(ParseError, "用量上限"):
                await fetch_post(ID, "second-token")
