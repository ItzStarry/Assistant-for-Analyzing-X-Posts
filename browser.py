"""Read a single permitted X post, or render a local, offline API receipt."""

import asyncio
import html
import re
from pathlib import Path
from urllib.parse import urlsplit

from .media import _valid_photo
from .models import ContentBlocked, Media, PageRefused, ParseError, Post
from .moderation import check_text


def _channel(channel: str) -> str | None:
    if channel not in ("chrome", "chromium"):
        raise ParseError("请检查浏览器通道设置。")
    return "chrome" if channel == "chrome" else None


# Read identities, controls and attachment ownership in the same DOM snapshot.
# A quoted post may be a nested article or a link-shaped div without an article.
_READ = r"""
({id, expanded, trackPending = false}) => {
    const visible = e => e && e.getClientRects().length > 0 &&
        getComputedStyle(e).visibility !== 'hidden';
    const any = (root, sel) => [...root.querySelectorAll(sel)].some(visible);
    const fail = reason => ({data: {error: reason}});
    const path = href => {
        if (!URL.canParse(href, location.href)) return '';
        const u = new URL(href, location.href);
        return /^(?:www\.)?(?:x|twitter)\.com$/.test(u.host) &&
            u.protocol === 'https:' && !u.username && !u.password ?
            u.pathname.replace(/\/$/, '') : '';
    };
    const here = path(location.href);
    if (/^\/(?:login|i\/flow|account\/access|account\/locked)/.test(here))
        return fail('login');
    const target = new RegExp('^/([a-zA-Z0-9_]{1,15}|i/web)/status/' + id + '$');
    const route = here.match(target);
    if (!route) return fail('identity');
    const root = document.querySelector('[data-testid="primaryColumn"]') ||
        document.querySelector('main') || document;
    const warning = /\b(?:(?:sensitive|adult|explicit|violent|graphic)\s+(?:content|media|materials?|images?|violence)|content\s+warnings?|possibly\s+sensitive|age.restricted|(?:sensitive|graphic)\s+(?:photos?|videos?)|(?:at least|over|aged?)\s+18|18\s+or\s+older)\b|(?:敏感|成人|血腥|暴力|露骨)(?:的)?(?:内容|內容|媒[体體]|[图圖]片|影像|暴力)|年[龄齡]限制|(?:年[满滿]|至少|未[满滿])\s*18\s*[岁歲]/i;
    const warningTag = '[data-testid*="sensitiveMedia" i], [data-testid="mediaInterstitial"], ' +
        '[data-testid="contentWarning"], [data-testid="adultContentWarning"]';
    const warnText = el => warning.test(el.getAttribute('aria-label') || '') ||
        warning.test(el.innerText || '');
    for (const overlay of document.querySelectorAll(
            '[role="dialog"], [data-testid="emptyState"], [data-testid="error-detail"], ' + warningTag)) {
        if (visible(overlay) && !overlay.closest('article') &&
                (overlay.matches(warningTag) || warnText(overlay))) return fail('blocked');
    }
    if (any(document, '[data-testid="loginButton"], input[autocomplete="username"], ' +
            'iframe[src*="captcha"], [data-testid="ocfEnterTextTextInput"], [role="dialog"]'))
        return fail('login');
    if (any(root, '[data-testid="emptyState"], [data-testid="error-detail"]'))
        return fail('unavailable');
    if (!any(document, '[data-testid="SideNav_AccountSwitcher_Button"], ' +
            '[data-testid="AppTabBar_Profile_Link"], [data-testid="SideNav_NewTweet_Button"]'))
        return false;
    const embedded = '[data-testid="quoteTweet"], [data-testid="quotedTweet"], ' +
        '[data-testid="card.wrapper"], div[role="link"], ' +
        // Real X players are also wrapped in placementTracking inside tweetPhoto.
        '[data-testid="placementTracking"]:not([data-testid="tweetPhoto"] *)';
    const matches = [];
    for (const article of root.querySelectorAll('article')) {
        if (!visible(article) || article.parentElement.closest('article,' + embedded)) continue;
        const own = sel => [...article.querySelectorAll(sel)].filter(e =>
            e.closest('article') === article && !e.closest(embedded));
        const times = own('a[href] time[datetime]').filter(visible);
        if (times.length !== 1) continue;
        const status = path(times[0].closest('a').href).match(target);
        if (!status || status[1] === 'i/web') continue;
        const handle = status[1];
        const names = own('[data-testid="User-Name"]').filter(visible);
        if (names.length !== 1 || (!['i/web', 'i'].includes(route[1]) &&
            route[1].toLowerCase() !== handle.toLowerCase())) return fail('identity');
        const links = [...names[0].querySelectorAll('a[href]')];
        if (!links.some(a => path(a.href).toLowerCase() === '/' + handle.toLowerCase()))
            return fail('identity');
        const shown = names[0].innerText.match(/(?:^|\s)@([a-zA-Z0-9_]{1,15})\b/g);
        if (shown && !shown.some(n => n.trim().toLowerCase() === '@' + handle.toLowerCase()))
            return fail('identity');
        matches.push({article, own, handle, created_at: times[0].dateTime});
    }
    if (!matches.length) return false;
    if (matches.length !== 1) return fail('identity');
    const {article, own, handle, created_at} = matches[0];
    if (own(warningTag).some(visible)) return fail('blocked');
    // A warning is a stop signal. Never click an interstitial's "Show" button.
    for (const div of own('div')) {
        if (!div.closest('[data-testid="tweetText"], [data-testid="User-Name"]') &&
            [...div.childNodes].some(n => n.nodeType === Node.TEXT_NODE && warning.test(n.data)) &&
            visible(div)) return fail('blocked');
    }
    for (const e of own('span, button, [aria-label], [role="button"], [role="note"], [role="alert"]')) {
        if (!visible(e) || e.closest('[data-testid="tweetText"], [data-testid="User-Name"]')) continue;
        if (warnText(e) && !e.querySelector('article,' + embedded)) return fail('blocked');
        if (e.matches('button, [role="button"]') &&
            !/^(play|pause|loading|播放|暂停|加载)/i.test(e.ariaLabel || '') &&
            e.closest('[data-testid="tweetPhoto"], [data-testid="videoComponent"]') &&
            /^(?:show|view|显示|查看|顯示|檢視)$/i.test((e.innerText || '').trim())) return fail('blocked');
    }
    if (own('[data-testid="icon-lock"], [data-testid="tweetUnavailable"], ' +
            '[data-testid="tweetTombstone"], ' +
            '[data-testid="exclusiveTweetBadge"], [data-testid="tweetLimitedActions"]')
            .some(visible)) return fail('unavailable');
    const restrictions = /protected (account|tweets|posts)|subscribers?[ -]only|only subscribers|only .*circle|受保护|已保护|仅限订阅|订阅者专享|仅限圈子/i;
    if (own('[aria-label], [data-testid="socialContext"], [role="note"]')
        .some(e => !e.closest('[data-testid="tweetText"]') &&
            restrictions.test(e.getAttribute('aria-label') || e.innerText)))
        return fail('unavailable');
    const more = own('[data-testid="tweet-text-show-more-link"]').find(visible);
    if (more) {
        if (expanded) return false;
        if (more.closest('a') && !target.test(path(more.closest('a').href)))
            return fail('identity');
        return {more, data: {expand: true}};
    }
    const bodies = own('[data-testid="tweetText"]').filter(visible);
    if (bodies.length > 1) return fail('identity');
    let text = '';
    if (bodies.length) {
        const copy = bodies[0].cloneNode(true);
        for (const img of copy.querySelectorAll('img[alt]')) img.replaceWith(img.alt);
        for (const br of copy.querySelectorAll('br')) br.replaceWith('\n');
        text = copy.textContent.trim();
    }
    const player = 'video, [data-testid="videoPlayer"], [data-testid="videoComponent"]';
    const media = [], photos = new Set();
    let emptyPlayer = false;
    const descriptions = [own('[data-testid="User-Name"]').find(visible).innerText];
    const photoLink = new RegExp('^/(' + handle + '|i/web)/status/' + id + '/photo/[1-9][0-9]*$', 'i');
    for (const el of own(player + ', [data-testid="tweetPhoto"] img, a[href*="/photo/"] img')) {
        if (!visible(el) || el.closest('[data-testid="tweetText"], [data-testid="User-Name"]')) continue;
        if (el.tagName === 'IMG') {
            const link = el.closest('a[href]');
            if (el.closest(player) || (link && !photoLink.test(path(link.href)))) continue;
            const url = el.currentSrc || el.src;
            if (!/^https:\/\/pbs\.twimg\.com\/media\//.test(url)) continue;
            const photo = el.closest('[data-testid="tweetPhoto"]');
            descriptions.push(el.alt, el.ariaLabel, el.title, photo?.ariaLabel, photo?.title);
            const key = new URL(url).pathname;
            if (!photos.has(key)) media.push({kind: 'photo', url});
            photos.add(key);
            continue;
        }
        if (el.querySelector(player)) continue;
        const src = [...el.querySelectorAll('source'), el].map(s =>
            [s.src || s.currentSrc || '', Number(s.dataset.bitrate) || 0]);
        if (!src.some(([url]) => url)) {
            emptyPlayer = true;
            continue;
        }
        const box = el.closest('[data-testid="videoComponent"]') ||
            el.closest('[data-testid="videoPlayer"]') || el;
        descriptions.push(el.ariaLabel, el.title, box.ariaLabel, box.title);
        const gif = /^https:\/\/pbs\.twimg\.com\/tweet_video_thumb\//.test(el.poster || '') ||
            src.some(([url]) => /^https:\/\/video\.twimg\.com\/tweet_video\//.test(url)) ||
            [box, ...box.querySelectorAll('span, [aria-label], [data-testid="gifBadge"]')].some(b =>
                visible(b) && (b.dataset.testid === 'gifBadge' ||
                /^(?:animated\s+)?gif(?:\s*动图)?$/i.test((b.ariaLabel || b.innerText || '').trim())));
        const poster = el.poster || box.querySelector('video[poster]')?.poster ||
            box.querySelector('img[src*="_video_thumb/"]')?.src || '';
        media.push({kind: gif ? 'animated_gif' : 'video', src, poster});
    }
    // A labelled photo slot can appear before the actual image. Wait for it
    // rather than releasing the caption while an attachment is still missing.
    const photoSlots = own('a[href*="/photo/"]').filter(a =>
        visible(a) && photoLink.test(path(a.href)) && !a.closest('[data-testid="tweetText"]'));
    const emptyPhoto = photoSlots.some(a => !a.querySelector('img[src*="pbs.twimg.com/media/"]')) ||
        own('[data-testid="tweetPhoto"]').some(box => visible(box) && !box.closest(player) &&
            !box.querySelector(player) && !box.querySelector('img[src*="pbs.twimg.com/media/"]'));
    // Ignore buffering controls of an already populated video and unrelated
    // activity in quoted posts, replies, link cards and advertisements.
    const busy = own('[role="progressbar"], [aria-busy="true"], [data-testid*="spinner" i], ' +
        '[data-testid*="skeleton" i], [data-testid="loading"], [aria-label="Loading" i], ' +
        '[aria-label="加载中"]').some(e => visible(e) && !e.closest(player) &&
        !e.closest('[data-testid="tweetText"], [data-testid="User-Name"]'));
    const pending = emptyPhoto || emptyPlayer || busy;
    if (pending && !trackPending) return false;
    if (!text && !media.length && !pending) return false;
    const labels = [];
    const units = {like:'likes', unlike:'likes', retweet:'reposts', unretweet:'reposts',
        analytics:'views', quotes:'quotes', likes:'likes', retweets:'reposts'};
    for (const el of own('[role="group"], button, a[href], [data-testid="like"], ' +
            '[data-testid="unlike"], [data-testid="retweet"], [data-testid="unretweet"]')) {
        if (!visible(el) || el.closest('[data-testid="tweetText"], [data-testid="User-Name"]')) continue;
        if (el.tagName === 'A' &&
                !path(el.href).toLowerCase().startsWith('/' + handle.toLowerCase() + '/status/' + id + '/'))
            continue;
        if (el.ariaLabel) labels.push(el.ariaLabel);
        if (el.getAttribute('role') === 'group') continue;
        const count = el.innerText.trim();
        const unit = units[el.dataset.testid] ||
            (el.tagName === 'A' && units[path(el.href).split('/').pop()]);
        labels.push(unit && /^[0-9,.]+\s*[KMB万亿萬億]?$/i.test(count) ? count + ' ' + unit : count);
    }
    for (const s of own('span')) {
        if (visible(s) && !s.closest('[data-testid="tweetText"], [data-testid="User-Name"]') &&
                /^(Views?|次查看|次浏览|浏览量)$/i.test(s.innerText.trim()))
            labels.push(s.parentElement.innerText);
    }
    return {article, data: {handle, text, created_at, media, labels, pending,
        missingSlot: emptyPhoto || emptyPlayer,
        descriptions: descriptions.filter(Boolean)}};
}
"""

_ERRORS = {
    "identity": "无法唯一核实主帖和作者。",
    "login": "专用账号需要重新登录或验证。",
    "unavailable": "帖子不可用或访问受限。",
}
_UNITS = {
    "views": r"views?\b|次查看|次浏览|浏览量|次觀看",
    "likes": r"likes?\b|个赞|次点赞|赞|喜歡",
    "reposts": r"(?:reposts?|retweets?)\b|次转帖|次转发|转帖|转发|次轉發",
    "quotes": r"quotes?\b|次引用|引用",
}


def _counts(labels: list[str]) -> dict:
    """Prefer full accessible counts. Preserve abbreviations and absent values."""
    counts = {}
    for key, word in _UNITS.items():
        for label in labels:
            m = re.search(
                rf"(?<![\d.])([0-9]+(?:,[0-9]{{3}})*(?:\.[0-9]+)?\s*[KMB万亿萬億]?)"
                rf"\s*(?:{word})", label, re.I,
            )
            if m:
                n = m[1].strip().replace(",", "")
                if n.isdecimal():
                    counts[key] = int(n)
                    break
                counts.setdefault(key, n)
    return counts


def _variants(sources: list) -> tuple[str, ...]:
    candidates = {}
    for url, rate in sources:
        try:
            u = urlsplit(url)
        except ValueError:
            continue
        if (u.scheme != "https" or u.netloc != "video.twimg.com"
                or not u.path.lower().endswith(".mp4")):
            continue
        size = re.search(r"/(\d{1,5})x(\d{1,5})/", u.path)
        pixels = int(size[1]) * int(size[2]) if size else 0
        candidates.setdefault(url, (rate, pixels))
    return tuple(sorted(candidates, key=candidates.get, reverse=True))


def _attachments(items: list) -> list[Media]:
    # Public video metadata numbers players (including GIFs) independently of photos.
    result = []
    photos = players = 0
    for item in items:
        if item["kind"] == "photo":
            if _valid_photo(item["url"]):
                photos += 1
                result.append(Media((item["url"],), photos, kind="photo"))
            continue
        players += 1
        src = item["src"]
        hls = next((url for url, _ in src if re.fullmatch(
            r"https://video\.twimg\.com/[^?#\s]+\.m3u8(?:\?[^#\s]+)?", url)
        ), "")
        result.append(Media(_variants(src), players, hls, kind=item["kind"],
                            poster=item.get("poster", "")))
    return result


def _check_snapshot(data: dict) -> None:
    if data.get("error") == "blocked":
        raise ContentBlocked("platform")
    if "error" in data:
        raise ParseError(_ERRORS[data["error"]])
    check_text(data.get("text", ""), *data.get("descriptions", ()))


_SETTLE_TIMEOUT = 14


async def _settled(page, post_id, article, initial, job):
    """Wait for hydration, including attachments mounted after the first text."""
    verify = f"""args => {{
        const hit = ({_READ})(args);
        if (hit && hit.data.error) return hit.data;
        return hit && hit.article === args.article && hit.data.handle === args.handle
            ? hit.data : null;
    }}"""
    args = {"id": post_id, "expanded": True, "trackPending": True,
            "article": article, "handle": initial["handle"]}

    async def read():
        current = await page.evaluate(verify, args)
        if not current:
            raise ParseError("页面已变化，无法确认主帖。")
        _check_snapshot(current)
        return current

    await article.scroll_into_view_if_needed(timeout=3000)
    minimum = len(initial["media"]) + int(initial["missingSlot"])
    stable = None
    clock = asyncio.get_running_loop().time
    current = await read()
    while True:
        items = current["media"]
        minimum = max(minimum, len(items) + int(current["missingSlot"]))
        # Ignore volatile counters and player time labels. A change to the actual
        # content or another loading phase restarts the stability window.
        state = (current["text"], items)
        if current["pending"] or len(items) < minimum:
            stable = None
        elif state != stable:
            stable, since = state, clock()
        elif clock() - since >= (1.0 if items else 2.0):
            try:
                image = await article.screenshot(
                    timeout=4500, animations="disabled",
                    style='article article, [data-testid="quoteTweet"], [data-testid="quotedTweet"], '
                          'article div[role="link"] { visibility: hidden !important }',
                )
            except Exception:
                image = None
            # Even a failed screenshot may have overlapped a late attachment.
            after = await read()
            if not after["pending"] and (after["text"], after["media"]) == stable:
                if image:
                    try:
                        (job / "post.png").write_bytes(image)
                    except OSError:
                        pass
                return after
            stable, current = None, after
            continue
        await asyncio.sleep(0.2)
        current = await read()


async def _collect(page, post_id: str, job: Path) -> Post:
    async with asyncio.timeout(20):
        # Chromium sometimes rejects goto() instead of returning the HTTP 403 response.
        statuses = []
        def observe(resp):
            if (resp.request.is_navigation_request() and resp.frame == page.main_frame
                    and urlsplit(resp.url).hostname == "x.com"
                    and urlsplit(resp.url).path.endswith("/status/" + post_id)):
                statuses.append(resp.status)
        page.on("response", observe)
        try:
            response = await page.goto(
                f"https://x.com/i/web/status/{post_id}", wait_until="domcontentloaded"
            )
        except Exception:
            if statuses and statuses[-1] == 403:
                raise PageRefused("X 拒绝浏览器访问帖子页面（403）。") from None
            raise
        finally:
            page.remove_listener("response", observe)
        if statuses and statuses[-1] == 403:
            raise PageRefused("X 拒绝浏览器访问帖子页面（403）。")
        if response is None or not response.ok:
            raise ParseError("无法读取帖子，请检查访问权限或稍后再试。")
        for expanded in (False, True):
            snapshot = await page.wait_for_function(
                _READ, arg={"id": post_id, "expanded": expanded, "trackPending": True}, polling=200
            )
            data = await snapshot.evaluate("result => result.data")
            _check_snapshot(data)
            if not data.get("expand"):
                break
            more = (await snapshot.get_property("more")).as_element()
            await more.click(timeout=3000)
        article = (await snapshot.get_property("article")).as_element()
    handle = data["handle"]
    try:
        async with asyncio.timeout(_SETTLE_TIMEOUT):
            data = await _settled(page, post_id, article, data, job)
    except TimeoutError:
        raise ParseError("主帖媒体尚未加载完成，请稍后重试。") from None
    media = _attachments(data["media"])
    return Post(
        id=post_id, url=f"https://x.com/{handle}/status/{post_id}",
        author=f"@{handle}", text=data["text"], created_at=data["created_at"],
        source="browser",
        media=media, unavailable_images=len(data["media"]) - len(media),
        **_counts(data["labels"]),
    )


def _player_key(url, *, poster=False):
    """Only X's CDN paths that name a specific asset, never a segment or a reply by order."""
    if not isinstance(url, str) or not re.fullmatch(r"[!-~]{1,4096}", url) or "\\" in url:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    host = "pbs.twimg.com" if poster else "video.twimg.com"
    if parsed.scheme != "https" or parsed.netloc != host or parsed.fragment:
        return None
    if poster:
        pattern = r"/(amplify_video|ext_tw_video)_thumb/([0-9]+)/(?:img/)?[\w.-]+\.(?:jpe?g|png|webp)"
        gif = r"/(tweet_video)_thumb/([\w-]+)\.(?:jpe?g|png|webp)"
    else:
        pattern = (r"/(amplify_video|ext_tw_video)/([0-9]+)/(?:pu/)?"
                   r"(?:pl/[\w.-]+\.m3u8|vid/(?:avc1/)?\d+x\d+/[\w.-]+\.mp4)")
        gif = r"/(tweet_video)/([\w-]+)\.mp4"
    match = re.fullmatch(pattern, parsed.path) or re.fullmatch(gif, parsed.path)
    return match.groups() if match else None


def _bind_players(post, seen):
    for item in post.media:
        if item.kind == "photo" or item.urls or item.hls_url:
            continue
        key = _player_key(item.poster, poster=True)
        if not key or key not in seen:
            continue
        if (item.kind == "animated_gif") != (key[0] == "tweet_video"):
            continue
        candidates = seen[key]
        item.urls = _variants([(url, 0) for url in candidates])
        item.hls_url = next((u for u in candidates if urlsplit(u).path.endswith(".m3u8")), "")


async def _read_with_players(page, post_id, job):
    # Blob URLs never leave the player. Keep only successful public master
    # playlists/media URLs seen during this navigation, without request headers.
    seen = {}

    def observe(response):
        if response.status not in (200, 206):
            return
        key = _player_key(response.url)
        if key:
            seen.setdefault(key, {})[response.url] = None

    page.on("response", observe)
    try:
        post = await _collect(page, post_id, job)
        for _ in range(13):
            _bind_players(post, seen)
            if not any(m.kind != "photo" and not m.urls and not m.hls_url
                       and _player_key(m.poster, poster=True) for m in post.media):
                break
            await asyncio.sleep(0.2)
        return post
    finally:
        page.remove_listener("response", observe)


async def fetch_browser(post_id: str, profile: Path, job: Path, channel: str) -> Post:
    """Use an existing, dedicated profile. Never initiate or retry a login."""
    if not isinstance(post_id, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", post_id):
        raise ParseError("帖子编号无效。")
    if not profile.is_dir():
        raise ParseError("未找到专用账号目录，请先手动登录。")
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            ctx = await pw.chromium.launch_persistent_context(
                str(profile), channel=_channel(channel), headless=True, timeout=15000,
                accept_downloads=False, service_workers="block", locale="en-US",
            )
            try:
                return await _read_with_players(await ctx.new_page(), post_id, job)
            finally:
                await ctx.close()
    except ParseError:
        raise
    except TimeoutError:
        raise ParseError("未及时确认主帖，请检查登录状态和帖子权限。") from None
    except Exception:
        raise ParseError("浏览器读取失败，请检查专用账号及浏览器环境。") from None


def _card_html(post: Post) -> str:
    def safe(value) -> str:
        return html.escape(str(value if value is not None else "未提供"))

    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <style>
    body {{margin:0; font:18px/1.6 'Microsoft YaHei',sans-serif;color:#153046}}
    article {{width:690px;padding:28px 36px;overflow-wrap:anywhere;border-top:6px solid #156877}}
    header,footer {{font-size:16px;color:#456276}}
    h1 {{font-size:22px;margin:14px 0 0}}
    p {{white-space:pre-wrap;margin:18px 0}}
    footer {{border-top:1px solid #acc5cd;padding-top:14px}}
    </style><article>
    <header>X 帖子复核　本地生成（{'公开嵌入数据' if post.source == 'embed' else 'API 数据'}）</header>
    <h1>{safe(post.author)}</h1><header>{safe(post.created_at or None)}</header>
    <p>{safe(post.text or '（无文字正文）')}</p>
    <footer>浏览 {safe(post.views)}　点赞 {safe(post.likes)}　转帖 {safe(post.reposts)}　引用 {safe(post.quotes)}
    <br>{safe(post.url)}</footer></article></html>"""


async def render_card(post: Post, job: Path, channel: str) -> Path:
    """An API receipt has no access to the profile, scripts or network."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                channel=_channel(channel), headless=True, timeout=15000,
            )
            try:
                async with asyncio.timeout(10):
                    page = await browser.new_page(
                        java_script_enabled=False, offline=True, service_workers="block"
                    )
                    await page.set_content(_card_html(post))
                    path = job / "card.png"
                    await page.locator("article").screenshot(path=str(path))
                    return path
            finally:
                await browser.close()
    except ParseError:
        raise
    except Exception:
        raise ParseError("本地复核卡片生成失败。") from None
