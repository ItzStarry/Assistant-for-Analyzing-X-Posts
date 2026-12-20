"""Read a single public X post using an app-only Bearer token."""

import hashlib
import json
import math
import re
import time
from urllib.parse import urlsplit

import aiohttp

from .models import Media, ParseError, Post
from .media import _valid_photo
from .moderation import check_flags, check_text

_MAX_BODY = 2 * 1024 * 1024
_QUERY = {
    "tweet.fields": "author_id,created_at,attachments,note_tweet,public_metrics,withheld,possibly_sensitive",
    "expansions": "author_id,attachments.media_keys",
    "user.fields": "name,username,protected",
    "media.fields": "media_key,type,variants,url,alt_text",
}
_ERRORS = {
    400: "X 接口拒绝查询，请检查帖子编号和接口字段。",
    401: "X 接口认证失败，请管理员检查令牌。",
    402: "X 接口额度不足，请管理员检查账户余额。",
    403: "无权访问该帖子或 X 接口。",
    404: "找不到该帖子，可能已删除或不可见。",
}
# Each incoming group message starts a new request. Honor backoff across groups,
# without keeping credentials or making automatic, potentially billable retries.
_backoff: dict[bytes, float] = {}


def _rate_limit(key: bytes, headers, body: dict) -> ParseError:
    capped = str(body.get("type", "")).endswith("/usage-capped")
    retry = headers.get("Retry-After", "")
    reset = headers.get("x-rate-limit-reset", "")
    if re.fullmatch(r"[0-9]{1,10}", retry):
        seconds = int(retry)
    elif re.fullmatch(r"[0-9]{1,12}", reset):
        seconds = math.ceil(int(reset) - time.time())
    else:
        seconds = 900 if capped else 60
    seconds = max(1, min(seconds, 86400))
    _backoff[key] = max(_backoff.get(key, 0), time.monotonic() + seconds)
    if capped:
        return ParseError("X 接口已达到用量上限，请管理员检查额度。")
    return ParseError(f"X 接口请求过于频繁，请在 {seconds} 秒后重试。")


async def _read_json(response: aiohttp.ClientResponse) -> dict:
    if (response.content_length or 0) > _MAX_BODY:
        raise ParseError("X 接口响应过大，已停止处理。")
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        if len(data) + len(chunk) > _MAX_BODY:
            raise ParseError("X 接口响应过大，已停止处理。")
        data.extend(chunk)
    try:
        result = json.loads(data)
    except (ValueError, RecursionError):
        result = None
    if not isinstance(result, dict):
        raise ParseError("X 接口返回的数据格式异常。")
    return result


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _items(value) -> list:
    return value if isinstance(value, list) else []


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _count(value) -> int | None:
    # A missing metric and an explicit zero have different meanings.
    return value if type(value) is int and value >= 0 else None


def _video_urls(media: dict) -> tuple[str, ...]:
    variants = {}
    for item in _items(media.get("variants")):
        variant = _as_dict(item)
        url = _text(variant.get("url"))
        if variant.get("content_type") != "video/mp4" or not url.isascii():
            continue
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if (
            parsed.scheme != "https"
            or parsed.netloc.lower() not in {"video.twimg.com", "video.twimg.com:443"}
            or not parsed.path
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url)
        ):
            continue
        rate = _count(variant.get("bit_rate")) or 0
        variants[url] = max(variants.get(url, 0), rate)
    return tuple(sorted(variants, key=variants.get, reverse=True))


def _main_media(data: dict, includes: dict) -> tuple[list[Media], int, int]:
    by_key = {
        item["media_key"]: item
        for item in _items(includes.get("media"))
        if isinstance(item, dict) and isinstance(item.get("media_key"), str)
    }
    keys = _items(_as_dict(data.get("attachments")).get("media_keys"))
    selected = []
    index = photos = missing = missing_images = 0
    # The includes array may also contain a quoted post's video, in any order.
    for key in dict.fromkeys(k for k in keys if isinstance(k, str)):
        media = by_key.get(key, {})
        check_flags(media)
        check_text(_text(media.get("alt_text")), _text(media.get("ext_alt_text")))
        kind = media.get("type")
        if kind == "photo":
            photos += 1
            url = _text(media.get("url"))
            if _valid_photo(url):
                selected.append(Media((url,), photos, kind="photo"))
            else:
                missing_images += 1
            continue
        if kind not in ("video", "animated_gif"):
            # A missing expansion cannot silently turn a media post into text.
            missing_images += 1
            continue
        index += 1
        urls = _video_urls(media)
        if urls:
            selected.append(Media(urls, index, kind=kind))
        else:
            for variant in _items(media.get("variants")):
                url = _text(_as_dict(variant).get("url"))
                if re.fullmatch(r"https://video\.twimg\.com/[^?#\s]+\.m3u8(?:\?[^#\s]+)?", url):
                    selected.append(Media((), index, url, kind))
                    break
            else:
                if kind == "animated_gif":
                    missing_images += 1
                else:
                    missing += 1
    return selected, missing, missing_images


def _parse_post(post_id: str, body: dict) -> Post:
    # A partial success can include both data and errors for missing expansions.
    data = _as_dict(body.get("data"))
    if data.get("id") != post_id:
        raise ParseError("未获取到指定的公开帖子，可能已删除或访问受限。")
    note = _as_dict(data.get("note_tweet"))
    long_post = _as_dict(data.get("note_post"))
    check_flags(data, note, long_post)
    texts = (_text(note.get("text")), _text(long_post.get("text")), _text(data.get("text")))
    check_text(*texts)
    if data.get("withheld"):
        raise ParseError("未获取到指定的公开帖子，可能已删除或访问受限。")
    includes = _as_dict(body.get("includes"))
    author_id = data.get("author_id")
    author = "未知作者"
    username = "i/web"
    for user in _items(includes.get("users")):
        if not isinstance(user, dict) or not author_id or user.get("id") != author_id:
            continue
        check_flags(user)
        check_text(_text(user.get("name")), _text(user.get("username")))
        if user.get("protected"):
            raise ParseError("受保护账号的帖子不予转发。")
        handle = _text(user.get("username"))
        if re.fullmatch(r"[a-zA-Z0-9_]{1,15}", handle):
            username = handle
            name = " ".join(_text(user.get("name")).split())
            author = f"{name} (@{handle})" if name else f"@{handle}"
        break
    metrics = _as_dict(data.get("public_metrics"))
    text = next((value for value in texts if value), "")
    attachments, unavailable, missing_images = _main_media(data, includes)
    if not text and not attachments:
        raise ParseError("未获取到可用的帖子正文或附件。")
    return Post(
        id=post_id,
        url=f"https://x.com/{username}/status/{post_id}",
        author=author,
        text=text,
        views=_count(metrics.get("impression_count")),
        likes=_count(metrics.get("like_count")),
        reposts=_count(metrics.get("retweet_count")),
        quotes=_count(metrics.get("quote_count")),
        media=attachments,
        unavailable_images=missing_images,
        unavailable_videos=unavailable,
        created_at=_text(data.get("created_at")),
    )


async def fetch_post(post_id: str, token: str) -> Post:
    """Fetch only the supplied numeric ID, never a caller-controlled URL."""
    if not isinstance(post_id, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", post_id):
        raise ParseError("X 帖子编号无效。")
    if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token):
        raise ParseError("请管理员检查 X 接口令牌配置。")
    key = hashlib.sha256(token.encode("ascii")).digest()
    now = time.monotonic()
    for expired in [k for k, deadline in _backoff.items() if deadline <= now]:
        del _backoff[expired]
    if key in _backoff:
        remaining = math.ceil(_backoff[key] - now)
        raise ParseError(f"X 接口正在限流，请在 {remaining} 秒后重试。")

    timeout = aiohttp.ClientTimeout(total=20, connect=5, sock_read=12)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                f"https://api.x.com/2/tweets/{post_id}",
                params=_QUERY,
                headers={"Authorization": f"Bearer {token}"},
                allow_redirects=False,
            ) as response:
                if response.status == 429:
                    try:
                        body = await _read_json(response)
                    except ParseError:
                        body = {}
                    raise _rate_limit(key, response.headers, body)
                if response.status != 200:
                    raise ParseError(_ERRORS.get(response.status, "X 接口暂时不可用。"))
                body = await _read_json(response)
    except TimeoutError:
        raise ParseError("查询 X 帖子超时，请稍后再试。") from None
    except (aiohttp.ClientError, OSError):
        raise ParseError("无法连接 X 接口，请稍后再试。") from None
    return _parse_post(post_id, body)
