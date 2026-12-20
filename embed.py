"""Read only publicly embeddable X posts, without account or API credentials."""
import asyncio
import json
import re

from .media import _main_urls, _valid_photo, _valid_url, public_details, public_session
from .models import ContentBlocked, Media, ParseError, Post
from .moderation import check_flags, check_text

_UNAVAILABLE = "无法确认该帖可公开嵌入，已停止解析。"


def _identity(data, pid):
    user = data.get("user") or {}
    handle = user.get("screen_name")
    if (data.get("id_str") != pid or data.get("__typename") != "Tweet"
            or not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,15}", handle)):
        raise ParseError(_UNAVAILABLE)
    check_flags(data, user)
    check_text(handle, user.get("name") or "", data.get("text") or "", data.get("full_text") or "")
    for field in ("note_tweet", "note_post", "video"):
        note = data.get(field)
        if isinstance(note, dict):
            check_flags(note)
            check_text(note.get("text"), note.get("alt_text"), note.get("ext_alt_text"))
    # Only the root attachment collections belong to this post. A quoted
    # post's warnings and media must never be merged into the current one.
    for field in ("mediaDetails", "photos"):
        for item in data.get(field) or ():
            if isinstance(item, dict):
                check_flags(item)
                check_text(item.get("alt_text") or "", item.get("ext_alt_text") or "",
                           item.get("altText") or "")
    if (user.get("protected") or any(data.get(k) for k in (
            "withheld", "retweeted_status", "isStaleEdit", "tombstone", "limitedActionResults"))):
        raise ParseError(_UNAVAILABLE)
    return handle


def _public_post(pid, data, proof):
    handle = _identity(data, pid)
    url = f"https://x.com/{handle}/status/{pid}"
    if (proof.get("type") != "rich" or proof.get("url") != url
            or proof.get("author_url") != f"https://x.com/{handle}"):
        raise ParseError(_UNAVAILABLE)
    likes = data.get("favorite_count")
    text = (data.get("full_text") or data.get("text") or "").strip()
    for field in ("note_tweet", "note_post"):
        note = data.get(field)
        if isinstance(note, dict) and isinstance(note.get("text"), str) and note["text"].strip():
            text = note["text"].strip()
            break
    # Only strip the media link belonging to the main post, not arbitrary URLs.
    media = data.get("mediaDetails") or []
    if not media and not data.get("video"):
        media = [{**p, "type": "photo", "media_url_https": p.get("url")}
                 for p in (data.get("photos") or []) if isinstance(p, dict)]
    for item in media:
        suffix = item.get("url")
        if suffix and text.endswith(suffix):
            text = text[:-len(suffix)].rstrip()
    post = Post(pid, url, f"@{handle}", text, source="embed",
                likes=likes if type(likes) is int and likes >= 0 else None,
                created_at=data.get("created_at") or "")
    videos = [m for m in media if m.get("type") in ("video", "animated_gif")]
    post.media = [Media((), n) for n in range(1, len(videos) + 1)]
    selected = []
    n = photos = 0
    for item in media:
        kind = item.get("type")
        if kind == "photo":
            photos += 1
            url = item.get("media_url_https") or item.get("media_url")
            if (_valid_photo(url) and all(str(item.get(k, pid)) == pid for k in
                    ("source_status_id_str", "source_status_id"))
                    and item.get("ext_media_availability", {}).get("status", "Available") == "Available"):
                selected.append(Media((url,), photos, kind="photo"))
            else:
                post.unavailable_images += 1
            continue
        if kind not in ("video", "animated_gif"):
            post.unavailable_images += 1
            continue
        n += 1
        try:
            urls = tuple(u for u in _main_urls(data, post, n) if _valid_url(u))
        except ContentBlocked:
            raise
        except ParseError:
            urls = ()
        if not urls or item.get("ext_media_availability", {}).get("status", "Available") != "Available":
            if kind == "animated_gif":
                post.unavailable_images += 1
            else:
                post.unavailable_videos += 1
        else:
            selected.append(Media(urls, n, kind=kind))
    post.media = selected
    if not post.media and not post.text:
        raise ParseError(_UNAVAILABLE)
    return post


async def read_public(pid: str, port: int) -> Post:
    if not re.fullmatch(r"[1-9][0-9]{0,18}", pid):
        raise ParseError(_UNAVAILABLE)
    try:
        async with asyncio.timeout(25), public_session(port) as session:
            data = await public_details(session, pid)
            handle = _identity(data, pid)
            params = {"url": f"https://x.com/{handle}/status/{pid}",
                      "omit_script": "true", "hide_thread": "true"}
            async with session.get("https://publish.x.com/oembed", params=params,
                                   allow_redirects=False) as response:
                if response.status != 200 or response.content_type != "application/json":
                    raise ParseError(_UNAVAILABLE)
                raw = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    raw.extend(chunk)
                    if len(raw) > 512 * 1024:
                        raise ParseError(_UNAVAILABLE)
                return _public_post(pid, data, json.loads(raw))
    except ContentBlocked:
        raise
    except Exception:
        raise ParseError(_UNAVAILABLE) from None
