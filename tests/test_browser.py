"""Exercise real headless Chromium against intercepted HTML. No X account or network."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from playwright.async_api import BrowserType, ElementHandle, Page, async_playwright

from tools.plugin_src.browser import (
    _READ, _card_html, _counts, _bind_players, _player_key, fetch_browser, render_card,
)
from tools.plugin_src.models import ContentBlocked, Media, ParseError, Post

ID = "123456"
URL = "https://x.com/i/web/status/" + ID
LOW = "https://video.twimg.com/test/480x270/main.mp4"
HIGH = "https://video.twimg.com/test/1280x720/main.mp4?tag=1"
SIGNED_IN = '<button data-testid="SideNav_AccountSwitcher_Button">Account</button>'
STAMP = "2026-02-02T12:34:56.000Z"


def article(pid=ID, body="正文", extra=""):
    return f"""<article style="width:460px">
        <div data-testid="User-Name"><a href="/Alice">Alice @Alice</a></div>
        <a href="/Alice/status/{pid}?s=19"><time datetime="{STAMP}">12:34</time></a>
        <div data-testid="tweetText">{body}</div>{extra}
        </article>"""


def document(content):
    return f'<!doctype html><meta charset="UTF-8">{SIGNED_IN}<main>{content}</main>'


def dimensions(path):
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG")
    return struct.unpack(">II", raw[16:24])


class BrowserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.job = root / "job"
        self.job.mkdir()
        self.profile = root / "test-profile"
        self.profile.mkdir()
        self.fixture = document(article())
        self.closed = []

    async def serve(self, route):
        if route.request.url == URL and route.request.is_navigation_request():
            await route.fulfill(content_type="text/html; charset=utf-8", body=self.fixture)
        else:
            await route.abort()

    async def offline_reader(self):
        original = BrowserType.launch_persistent_context

        async def launch(engine, *args, **kwargs):
            ctx = await original(engine, *args, offline=True, **kwargs)
            ctx.on("close", lambda _: self.closed.append(True))
            await ctx.route("**/*", self.serve)
            return ctx

        with patch.object(BrowserType, "launch_persistent_context", launch):
            return await fetch_browser(ID, self.profile, self.job, "chromium")

    async def test_primary_article_only_expansion_and_media_order(self):
        quote = """
            <div data-testid="User-Name"><a href="/Other">@Other</a></div>
            <a href="/Other/status/222"><time datetime="2025-01-01">12:00</time></a>
            <div data-testid="tweetText">引用</div>
            <button aria-label="900 quotes">900</button>
            <video src="blob:null/wrong"></video>"""
        extra = f"""
            <button data-testid="tweet-text-show-more-link"
                onclick="this.previousElementSibling.innerHTML='全文&lt;br&gt;123 likes';this.remove()">
                More</button>
            <div role="link">{quote}</div>
            <div data-testid="videoPlayer">
              <video preload="none">
                <source src="{LOW}"><source src="{HIGH}"><source src="{LOW}">
                <source src="https://video.twimg.com.invalid/bad.mp4">
              </video>
            </div>
            <video src="blob:null/abc" preload="none"></video>
            <video hidden src="blob:null/hidden" preload="none"></video>
            <div role="group" aria-label="21 replies, 19 reposts, 0 likes, 8,432 views">
              <button aria-label="8.4K views">Views</button>
            </div>"""
        self.fixture = document(
            article("1234567", "不同编号") + article(body="预览", extra=extra)
            + article("111", "回复", '<video src="blob:null/wrong"></video>')
        )
        post = await self.offline_reader()
        self.assertEqual(post.id, ID)
        self.assertEqual(post.author, "@Alice")
        self.assertEqual(post.url, f"https://x.com/Alice/status/{ID}")
        self.assertEqual(post.created_at, STAMP)
        self.assertEqual(post.text, "全文\n123 likes")
        self.assertEqual((post.views, post.likes, post.reposts, post.quotes), (8432, 0, 19, None))
        self.assertEqual(post.media, [Media((HIGH, LOW), 1), Media((), 2)])
        self.assertEqual(dimensions(self.job / "post.png")[0], 460)
        self.assertEqual(self.closed, [True])

    async def test_photo_only_excludes_other_posts_and_thumbnails(self):
        photo = "https://pbs.twimg.com/media/Photo123?format=jpg&name=large"
        other = "https://pbs.twimg.com/media/Other.jpg"
        image = f'<img width="40" height="20" src="{other}">'
        self.fixture = document(article(body="", extra=f"""
            <a href="/Alice/status/{ID}/photo/1"><div data-testid="tweetPhoto">
                <img width="40" height="20" src="{photo}">
            </div></a>
            <div data-testid="tweetPhoto">
                <img width="40" height="20" src="https://pbs.twimg.com/ext_tw_video_thumb/1.jpg">
                <a href="/Alice/status/999/photo/1">{image}</a>
            </div>
            <div data-testid="quoteTweet"><div data-testid="tweetPhoto">{image}</div></div>
            <div data-testid="Tweet-User-Avatar">{image}</div>
        """) + article("999", extra=f'<div data-testid="tweetPhoto">{image}</div>'))
        post = await self.offline_reader()
        self.assertEqual(post.media, [Media((photo,), 1, kind="photo")])

    async def test_unloaded_photo_never_approves_text_alone(self):
        self.fixture = document(article(body="hello", extra=f"""
            <a href="/Alice/status/{ID}/photo/8">picture loading</a>
        """))
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page(offline=True, service_workers="block")
                await page.route("**/*", self.serve)
                await page.goto(URL)
                self.assertFalse(await page.evaluate(_READ, {"id": ID, "expanded": False}))
            finally:
                await browser.close()

    async def test_delayed_spinner_player_then_gif_and_photo(self):
        photo = "https://pbs.twimg.com/media/Still.jpg"
        gif = "https://video.twimg.com/tweet_video/Loop.mp4"
        poster = "https://pbs.twimg.com/ext_tw_video_thumb/123/a.jpg"
        extra = f"""
            <span id="spin" role="progressbar">Loading</span>
            <div data-testid="tweetPhoto" id="photo"></div>
            <div data-testid="videoComponent" id="gif"><button>Play</button></div>
            <script>
            setTimeout(() => document.getElementById('spin').outerHTML =
                '<video preload="none" poster="{poster}" src="{HIGH}"></video>', 1300);
            setTimeout(() => document.getElementById('photo').innerHTML =
                '<img width="80" height="30" src="{photo}">', 1500);
            setTimeout(() => document.getElementById('gif').innerHTML =
                '<video preload="none" src="{gif}"></video>', 2300);
            </script>"""
        self.fixture = document(article(extra=extra))
        post = await self.offline_reader()
        self.assertEqual(post.media, [Media((HIGH,), 1), Media((photo,), kind="photo"),
                                      Media((gif,), 2, kind="animated_gif")])
        self.assertEqual(post.media[0].poster, poster)

    async def test_delayed_unmarked_video_and_second_mount(self):
        self.fixture = document(article(extra=f"""
            <div id="slots"></div><script>
            const slots = document.getElementById("slots");
            setTimeout(() => slots.innerHTML = '<video preload="none" src="{HIGH}"></video>', 1100);
            setTimeout(() => slots.insertAdjacentHTML("beforeend",
                '<video preload="none" src="{LOW}"></video>'), 1800);
            </script>"""))
        post = await self.offline_reader()
        self.assertEqual(post.media, [Media((HIGH,), 1), Media((LOW,), 2)])

    async def test_unfinished_primary_spinner_refuses_caption(self):
        self.fixture = document(article(extra='<span role="progressbar">Loading</span>'))
        with patch("tools.plugin_src.browser._SETTLE_TIMEOUT", 2.6):
            with self.assertRaisesRegex(ParseError, "尚未加载"):
                await self.offline_reader()
        self.assertFalse((self.job / "post.png").exists())

    async def test_reply_ad_quote_spinners_do_not_block_text_only(self):
        busy = '<span role="progressbar">loading</span>'
        extra = (f'<div data-testid="quoteTweet">{busy}</div>'
                 f'<div data-testid="placementTracking">{busy}</div>')
        self.fixture = document(article(extra=extra) + article("777", extra=busy))
        post = await self.offline_reader()
        self.assertEqual(post.media, [])

    def test_player_matching_is_by_media_identity_only(self):
        poster = "https://pbs.twimg.com/amplify_video_thumb/123/img/demo.jpg"
        master = "https://video.twimg.com/amplify_video/123/pl/master.m3u8?tag=1"
        item = Media((), poster=poster)
        post = Post(ID, URL, "@Alice", "hello", media=[item])
        _bind_players(post, {("amplify_video","345"): [master.replace("123", "345")]})
        self.assertEqual(item.hls_url, "")
        _bind_players(post, {_player_key(master): [master]})
        self.assertEqual(item.hls_url, master)
        for bad in (master.replace("video.twimg.com","video.twimg.com.invalid"),
                    master.replace("pl/", "pl/avc1/320x400/"),
                    master.replace("pl/master.m3u8", "aud/mp4a/0/0/32000/init.mp4"),
                    master.replace("https:", "http:")):
            self.assertIsNone(_player_key(bad))

    async def test_real_player_wrapper_is_not_an_ad(self):
        self.fixture = document(article(extra=f"""
            <div data-testid="tweetPhoto">
              <div data-testid="placementTracking">
                <div data-testid="videoPlayer"><div data-testid="videoComponent">
                  <video preload="none" src="{HIGH}"></video>
                </div></div>
              </div>
            </div>
            <div data-testid="placementTracking"><video src="{LOW}"></video></div>"""))
        post = await self.offline_reader()
        self.assertEqual(post.media, [Media((HIGH,))])

    async def test_attachment_change_during_screenshot_retries(self):
        calls = []
        async def shot(article_handle, **kwargs):
            if not calls:
                await article_handle.evaluate(
                    """(a, src) => {const v = document.createElement("video");
                    v.preload = "none"; v.src = src; a.append(v);}""", HIGH)
            calls.append(True)
            return bytes([len(calls)])
        with patch.object(ElementHandle, "screenshot", shot):
            post = await self.offline_reader()
        self.assertEqual(post.media, [Media((HIGH,), 1)])
        self.assertEqual((self.job / "post.png").read_bytes(), bytes([2]))

    async def test_mixed_gif_photo_and_video_order(self):
        gif = "https://video.twimg.com/tweet_video/Clip123.mp4"
        photo = "https://pbs.twimg.com/media/Photo123.jpg"
        self.fixture = document(article(body="GIF", extra=f"""
            <video preload="none" src="{gif}"></video>
            <div data-testid="tweetPhoto"><img width="40" height="20" src="{photo}"></div>
            <div data-testid="videoComponent"><video src="blob:null/gif"></video>
                <span>GIF</span></div>
            <video preload="none" src="{HIGH}"></video>"""))
        post = await self.offline_reader()
        self.assertEqual(post.media, [
            Media((gif,), 1, kind="animated_gif"), Media((photo,), 1, kind="photo"),
            Media((), 2, kind="animated_gif"), Media((HIGH,), 3),
        ])

    async def test_all_photos_and_gifs_after_fourth_excluding_unrelated_warnings(self):
        photos = [f"https://pbs.twimg.com/media/Test_{n}.jpg" for n in range(1, 7)]
        gifs = [f"https://video.twimg.com/tweet_video/Loop_{n}.mp4" for n in range(1, 7)]
        extra = ""
        expected = []
        for n, (photo, gif) in enumerate(zip(photos, gifs), 1):
            extra += (f'<a href="/Alice/status/{ID}/photo/{n}">'
                      f'<img width="40" height="20" src="{photo}"></a>'
                      f'<video preload="none" src="{gif}"></video>')
            expected.extend([Media((photo,), n, kind="photo"), Media((gif,), n, kind="animated_gif")])
        warning = '<span data-testid="sensitiveMediaWarning">Sensitive media</span>'
        extra += f'<div data-testid="quoteTweet">{warning}</div>'
        self.fixture = document(article(body="", extra=extra) + article("22", "18+", warning))
        post = await self.offline_reader()
        self.assertEqual(post.media, expected)

    async def test_warning_does_not_match_inside_ordinary_word(self):
        self.fixture = document(article(extra='<span>Photographic images</span>'))
        self.assertEqual((await self.offline_reader()).id, ID)

    async def test_sensitive_overlays_and_metadata_prevent_screenshot(self):
        image = ('<div data-testid="tweetPhoto"><img width="40" height="20" '
                 'src="https://pbs.twimg.com/media/Sample.jpg" alt="18+"></div>')
        with patch.object(ElementHandle, "screenshot") as shot:
            for content in (
                article(extra='<span data-testid="sensitiveMediaWarning">Warning</span>'),
                article(extra='<div data-testid="tweetPhoto"><button>Show</button></div>'),
                article(extra='<span>This post may contain sensitive content.</span>'),
                article(extra='<span>Sensitive videos</span>'),
                article(extra='<div>Warning: Adult content</div>'),
                article(body="18+"),
                article(body="", extra=image),
                '<div role="dialog">查看此内容必须年满 18 岁<button data-testid="loginButton">登录</button></div>',
            ):
                with self.subTest(content=content):
                    self.fixture = document(content)
                    with self.assertRaises(ContentBlocked):
                        await self.offline_reader()
            shot.assert_not_called()
        self.assertFalse((self.job / "post.png").exists())

    async def test_reject_ambiguous_mismatched_or_restricted_pages(self):
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page(offline=True, service_workers="block")
                await page.route("**/*", self.serve)
                await page.goto(URL)
                for case, content in {
                    "signed out": document(article()).replace(SIGNED_IN, ""),
                    "challenge": document('<div role="dialog">verify</div>' + article()),
                    "login": document('<button data-testid="loginButton">login</button>' + article()),
                    "unavailable": document('<div data-testid="emptyState">deleted</div>'),
                    "protected": document(article(extra='<span aria-label="Protected account">lock</span>')),
                    "duplicate": document(article() + article()),
                    "wrong id": document(article("1234567")),
                    "external": document(article().replace('/Alice/status/', 'https://evil.test/Alice/status/')),
                    "wrong author": document(article().replace('href="/Alice"', 'href="/Bob"')),
                    "only a quote": document(article("22", extra=article())),
                    "role link": document(article("22", extra=f'<div role="link">{article()}</div>')),
                }.items():
                    with self.subTest(case=case):
                        await page.set_content(content)
                        result = await page.evaluate(_READ, {"id": ID, "expanded": False})
                        self.assertTrue(not result or "error" in result["data"])
                controls = f"""<button data-testid="like">3.4K</button>
                    <a href="/Alice/status/{ID}/quotes">9</a>
                    <a href="/Alice/status/777/analytics">908</a>
                    <div><span>400</span> <span>Views</span></div>"""
                await page.set_content(document(article(extra=controls)))
                result = await page.evaluate(_READ, {"id": ID, "expanded": False})
                self.assertEqual(_counts(result["data"]["labels"]),
                                 {"views": 400, "likes": "3.4K", "quotes": 9})
            finally:
                await browser.close()

    async def test_timeout_closes_profile_and_keeps_local_details_private(self):
        with patch.object(Page, "wait_for_function", side_effect=TimeoutError("test-secret")):
            with self.assertRaises(ParseError) as raised:
                await self.offline_reader()
        self.assertNotIn("test-secret", str(raised.exception))
        self.assertFalse((self.job / "post.png").exists())
        self.assertEqual(self.closed, [True])

    async def test_screenshot_failure_keeps_verified_text(self):
        with patch.object(ElementHandle, "screenshot", side_effect=OSError("write failed")):
            post = await self.offline_reader()
        self.assertEqual(post.text, "正文")
        self.assertEqual(post.media, [])
        self.assertFalse((self.job / "post.png").exists())
        self.assertEqual(self.closed, [True])

    async def test_missing_profile_and_invalid_id_do_not_launch(self):
        with patch.object(BrowserType, "launch_persistent_context") as launch:
            for pid, profile in ((ID, self.profile / "missing"), ("123?x", self.profile)):
                with self.assertRaises(ParseError):
                    await fetch_browser(pid, profile, self.job, "chromium")
            launch.assert_not_called()

    async def test_offline_api_card_escapes_all_post_fields(self):
        payload = '<img src="https://invalid.test"><script>alert(1)</script>'
        post = Post(ID, URL, payload, payload, views=0, likes=None, created_at=payload)
        markup = _card_html(post)
        self.assertNotIn("<img", markup)
        self.assertNotIn("<script", markup)
        self.assertIn("本地生成", markup)
        self.assertIn("浏览 0", markup)
        self.assertIn("点赞 未提供", markup)
        path = await render_card(post, self.job, "chromium")
        self.assertEqual(path, self.job / "card.png")
        self.assertGreater(dimensions(path)[1], 100)
        self.assertFalse((self.job / "post.png").exists())

    def test_counts_do_not_invent_precision(self):
        self.assertEqual(_counts(["1.7万 次查看", "2,567 个赞", "3 次引用", "0 次转帖"]),
                         {"views": "1.7万", "likes": 2567, "quotes": 3, "reposts": 0})
        self.assertEqual(_counts(["1.2K Likes", "1,235 Likes", "Repost"]), {"likes": 1235})
        self.assertEqual(_counts(["Share", "Like"]), {})


if __name__ == "__main__":
    unittest.main()
