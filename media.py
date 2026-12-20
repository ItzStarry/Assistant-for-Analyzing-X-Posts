"""Fetch only the selected post's MP4, then prepare a local QQ video."""

import asyncio
import ipaddress
import json
import math
import re
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from yarl import URL

from .models import Media, ParseError, Post
from .moderation import check_flags, check_text

_DOWNLOAD_LIMIT = 200 * 1024**2
_METADATA_LIMIT = 2 * 1024**2
_UNAVAILABLE = "无法确认主帖视频来源，已跳过该视频。"
_TOO_BIG = "视频过大，无法在当前群聊中发送。"
_INVALID = "未检测到有效的 MP4 视频。"
_INPUT = (
    "-protocol_whitelist", "file", "-f", "mov",
    "-enable_drefs", "0", "-max_streams", "16",
)


class _PublicResolver(aiohttp.ThreadedResolver):
    """Validate the actual addresses used by the connector, without a second lookup."""

    async def resolve(self, host, port=0, family=0):
        records = await super().resolve(host, port, family)
        for record in records:
            ip = ipaddress.ip_address(record["host"])
            ip = getattr(ip, "ipv4_mapped", None) or ip
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                raise ParseError(_UNAVAILABLE)
        return records


def _valid_photo(value: str) -> bool:
    return isinstance(value, str) and len(value) <= 4096 and bool(re.fullmatch(
        r"https://pbs\.twimg\.com(?::443)?/media/[A-Za-z0-9_-]+"
        r"(?:\.(?:jpe?g|png|webp|gif))?(?:\?[a-zA-Z0-9_=&%+.-]+)?", value, re.I))


def _valid_url(value: str) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"[!-~]{1,4096}", value):
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.netloc.lower() in {"video.twimg.com", "video.twimg.com:443"}
        and parsed.path.lower().endswith(".mp4")
        and not parsed.fragment
        and "\\" not in value
    )


def _query(post_id: str) -> dict[str, str]:
    # yt-dlp's playlist extractor mixes the main tweet with quoted media.
    # Use only its query builder; all network I/O stays in our restricted session.
    from yt_dlp.extractor.twitter import TwitterIE

    return {"id": post_id, "token": TwitterIE()._generate_syndication_token(post_id)}


def _main_urls(data: dict, post: Post, index: int) -> tuple[str, ...]:
    if (
        str(data.get("id_str") or data.get("id")) != post.id
        or data.get("retweeted_status") or data.get("user", {}).get("protected")
    ):
        raise ParseError(_UNAVAILABLE)
    # Only the root mediaDetails belongs to the target. Never inspect quoted_tweet.
    videos = [
        m for m in data.get("mediaDetails", [])
        if m.get("type") in {"video", "animated_gif"}
    ]
    if (
        [item.index for item in post.media if item.kind != "photo"] != list(range(1, len(videos) + 1))
        or not 1 <= index <= len(videos)
    ):
        raise ParseError(_UNAVAILABLE)
    video = videos[index - 1]
    for field in ("source_status_id_str", "source_status_id"):
        if field in video and str(video[field]) != post.id:
            raise ParseError(_UNAVAILABLE)
    variants = video.get("video_info", {}).get("variants", [])
    return tuple(
        v.get("url") for v in sorted(variants, key=lambda v: v.get("bitrate") or 0, reverse=True)
        if v.get("content_type") == "video/mp4"
    )


async def public_details(session, pid: str) -> dict:
    query = await asyncio.to_thread(_query, pid)
    async with session.get(
        "https://cdn.syndication.twimg.com/tweet-result",
        params=query, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=12),
    ) as response:
        if response.status != 200:
            raise ParseError(_UNAVAILABLE)
        body = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            if len(body) + len(chunk) > _METADATA_LIMIT:
                raise ParseError(_UNAVAILABLE)
            body.extend(chunk)
        data = json.loads(body)
        if not isinstance(data, dict) or str(data.get("id_str") or data.get("id")) != pid:
            raise ParseError(_UNAVAILABLE)
        _check_details(data)
        return data


def _check_details(data):
    """Also guard blob video lookups, which can add labels unseen in the DOM."""
    user = data.get("user") or {}
    check_flags(data, user)
    check_text(data.get("text"), data.get("full_text"), user.get("screen_name"), user.get("name"))
    for name in ("note_post", "note_tweet"):
        note = data.get(name)
        if isinstance(note, dict):
            check_flags(note)
            check_text(note.get("text"))
    for field in ("mediaDetails", "photos"):
        for item in data.get(field) or []:
            check_flags(item)
            check_text(item.get("alt_text"), item.get("ext_alt_text"), item.get("altText"))


async def _web_urls(session, post: Post, index: int) -> tuple[str, ...]:
    return _main_urls(await public_details(session, post.id), post, index)


async def resolve_players(post, port):
    """Identify browser blob players before choosing a QQ message type."""
    pending = [m for m in post.media if m.kind != "photo" and not m.urls and not m.hls_url]
    if not pending:
        return
    async with public_session(port) as session:
        data = await public_details(session, post.id)
    _check_details(data)
    players = [m for m in data.get("mediaDetails", []) if m.get("type") in ("video", "animated_gif")]
    for item in pending:
        try:
            item.urls = tuple(u for u in _main_urls(data, post, item.index) if _valid_url(u))
        except ParseError:
            continue
        if players[item.index-1]["type"] == "animated_gif":
            item.kind = "animated_gif"


async def _select_url(session, urls: tuple[str, ...], max_bytes: int) -> URL:
    candidates = list(dict.fromkeys(u for u in urls if _valid_url(u)))[:6]
    if not candidates:
        raise ParseError(_UNAVAILABLE)
    if len(candidates) == 1:
        return URL(candidates[0], encoded=True)

    # In descending quality order: the first proven fit wins. For oversized
    # clips prefer the smallest source, and compress only once.
    unknown = smallest = None
    smallest_size = _DOWNLOAD_LIMIT + 1
    for candidate in candidates:
        url = URL(candidate, encoded=True)
        try:
            async with session.head(
                url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=4),
            ) as response:
                if response.status not in (200, 405, 501):
                    continue
                size = response.content_length if response.status == 200 else None
        except (aiohttp.ClientError, TimeoutError):
            size = None
        if size is None:
            unknown = unknown or url
        elif 0 < size <= max_bytes:
            return url
        elif max_bytes < size < smallest_size:
            smallest_size, smallest = size, url
    if unknown or smallest:
        return unknown or smallest
    raise ParseError("没有可下载且大小合适的 MP4 视频。")


def public_session(port=0):
    # A local proxy resolves the host itself. No user-supplied URL, cookie or token.
    if type(port) is not int or not 0 <= port <= 65535:
        raise ParseError("请检查本机媒体代理端口。")
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(resolver=_PublicResolver()),
        proxy=f"http://127.0.0.1:{port}" if port else None,
        cookie_jar=aiohttp.DummyCookieJar(), trust_env=False,
        auto_decompress=False, headers={"Accept-Encoding": "identity"},
        timeout=aiohttp.ClientTimeout(total=60, connect=8, sock_read=15),
    )


async def _download(post: Post, media: Media, target: Path, max_bytes: int, *, proxy_port=0) -> None:
    async with public_session(proxy_port) as session:
        if not media.urls and media.hls_url:
            from .hls import download_hls
            await download_hls(session, media.hls_url, target, _DOWNLOAD_LIMIT, _run)
            return
        urls = media.urls or await _web_urls(session, post, media.index)
        selected = await _select_url(session, urls, max_bytes)
        async with session.get(selected, allow_redirects=False) as response:
            if response.status != 200:
                raise ParseError("主帖视频暂时无法下载。")
            if (response.content_length or 0) > _DOWNLOAD_LIMIT:
                raise ParseError(_TOO_BIG)
            size = 0
            with target.open("xb") as stream:
                async for chunk in response.content.iter_chunked(256 * 1024):
                    size += len(chunk)
                    if size > _DOWNLOAD_LIMIT:
                        raise ParseError(_TOO_BIG)
                    await asyncio.to_thread(stream.write, chunk)
            if size == 0 or response.content_length not in (None, size):
                raise ParseError("视频下载不完整。")


async def _run(program: str, *args, timeout: float) -> bytes:
    # Also works with a Windows selector event loop lacking subprocess support.
    try:
        proc = subprocess.Popen(
            [program, "-v", "error", *args],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError:
        raise ParseError("请管理员检查 FFmpeg 和 ffprobe 是否已安装。") from None
    task = asyncio.create_task(asyncio.to_thread(proc.communicate))
    try:
        out, _ = await asyncio.wait_for(asyncio.shield(task), timeout)
    finally:
        if not task.done():
            with suppress(ProcessLookupError):
                proc.kill()
            await task
    if proc.returncode:
        raise ParseError(_INVALID if program == "ffprobe" else "视频处理失败。")
    return out


@dataclass(frozen=True)
class _Clip:
    duration: float
    audio: bool
    compatible: bool


async def _probe(path: Path) -> _Clip:
    with path.open("rb") as f:
        if f.read(8)[4:] != b"ftyp":
            raise ParseError(_INVALID)
    out = await _run(
        "ffprobe", *_INPUT, "-count_packets", "-show_entries",
        "stream=codec_type,codec_name,width,height,pix_fmt,nb_read_packets:"
        "stream_disposition=attached_pic:format=duration", "-of", "json", path,
        timeout=15,
    )
    result = json.loads(out)
    streams = result.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(result.get("format", {}).get("duration", 0))
    w, h = video.get("width", 0), video.get("height", 0)
    if (
        not 0 < duration <= 21600 or not 2 <= w <= 8192 or not 2 <= h <= 8192
        or video.get("disposition", {}).get("attached_pic")
        or int(video.get("nb_read_packets", 0)) < 1
    ):
        raise ParseError(_INVALID)
    compatible = (
        video.get("codec_name") == "h264" and video.get("pix_fmt") == "yuv420p"
        and not (w % 2 or h % 2) and (audio is None or audio.get("codec_name") == "aac")
    )
    return _Clip(duration, audio is not None, compatible)


async def _convert(source: Path, output: Path, clip: _Clip, limit: int) -> None:
    compress = source.stat().st_size > limit
    for _ in range(2):
        codec = ["-c", "copy"]
        if compress or not clip.compatible:
            rate = ["-crf", "23"]
            if compress:
                kbps = int(limit * 8 * 0.92 / clip.duration / 1000) - (128 if clip.audio else 0)
                if kbps < 100:
                    raise ParseError(_TOO_BIG)
                rate = ["-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k"]
            codec = [
                # X can serve full-range H.264. Merely setting pix_fmt preserves the
                # full-range bit, which ffprobe then reports as yuvj420p again.
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv,format=yuv420p",
                "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", *rate,
                "-c:a", "aac", "-b:a", "128k",
            ]
        await _run(
            "ffmpeg", "-nostdin", "-y", "-xerror", *_INPUT, "-i", source,
            "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
            *codec, "-movflags", "+faststart", "-fs", str(limit + 1024**2), output, timeout=90,
        )
        if output.stat().st_size <= limit:
            result = await _probe(output)
            if (
                not result.compatible or result.audio != clip.audio
                or not math.isclose(result.duration, clip.duration, rel_tol=0.005, abs_tol=0.5)
            ):
                raise ParseError("视频转换后校验失败。")
            # Packet counts alone cannot show that a copied stream decodes.
            await _run(
                "ffmpeg", "-nostdin", "-xerror", "-abort_on", "empty_output",
                *_INPUT, "-i", output, "-map", "0:v:0", "-frames:v", "1",
                "-f", "null", "-", timeout=12,
            )
            return
        if compress:
            break
        compress = True
    raise ParseError(_TOO_BIG)


async def prepare_video(post: Post, media: Media, job: Path, max_bytes: int, *, proxy_port=0) -> Path:
    """Write one validated video to its own empty job directory."""
    source, output = job / "source.part", job / "convert.mp4"
    dest = job / "video.mp4"
    if any(p.exists() or p.is_symlink() for p in (source, output, dest)):
        raise ParseError("视频临时目录已占用。")
    try:
        if (
            not re.fullmatch(r"[1-9][0-9]{0,18}", post.id)
            or media not in post.media or media.index < 1 or max_bytes <= 0
        ):
            raise ParseError(_UNAVAILABLE)
        async with asyncio.timeout(175):
            kwargs = {"proxy_port": proxy_port} if proxy_port else {}
            await _download(post, media, source, max_bytes, **kwargs)
            clip = await _probe(source)
            await _convert(source, output, clip, max_bytes)
            return output.replace(dest)
    except ParseError:
        raise
    except TimeoutError:
        raise ParseError("视频下载或处理超时。") from None
    except Exception:
        raise ParseError("无法获取或处理主帖视频。") from None
    finally:
        for path in (source, output):
            with suppress(OSError):
                path.unlink(missing_ok=True)


_IMAGE_LIMIT = 10 * 1024**2


def _checked_image(raw: bytes, animated=False) -> bytes:
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "GIF", "WEBP")) as image:
        if image.width * image.height > 32_000_000:
            raise ParseError("图片尺寸过大。")
        if animated and (image.format != "GIF" or not image.is_animated):
            raise ParseError("无法生成多帧 GIF。")
        image.load()
        if image.format == "WEBP" and not image.is_animated:
            out = BytesIO()
            image.save(out, format="PNG")
            raw = out.getvalue()
        if len(raw) > _IMAGE_LIMIT:
            raise ParseError("图片超过 10 MiB。")
    return raw


async def prepare_image(post, item, port=0):
    """Return image bytes only. Never hand a video or a remote URL to QQ."""
    import tempfile

    if item not in post.media or item.index < 1:
        raise ParseError("未能确认主帖图片。")
    if item.kind == "photo":
        if not item.urls or not _valid_photo(item.urls[0]):
            raise ParseError("图片来源无效。")
        async with public_session(port) as session:
            async with session.get(item.urls[0], allow_redirects=False) as response:
                size = response.content_length
                if response.status != 200 or (size or 0) > _IMAGE_LIMIT:
                    raise ParseError("图片无法下载或超过 10 MiB。")
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    if len(data) + len(chunk) > _IMAGE_LIMIT:
                        raise ParseError("图片超过 10 MiB。")
                    data.extend(chunk)
                if size is not None and len(data) != size:
                    raise ParseError("图片下载不完整。")
        return await asyncio.to_thread(_checked_image, bytes(data))
    if item.kind != "animated_gif":
        raise ParseError("附件不是动图。")
    with tempfile.TemporaryDirectory(prefix="astrbot-gif-") as folder:
        source, dest = Path(folder)/"source.part", Path(folder)/"loop.gif"
        await _download(post, item, source, _IMAGE_LIMIT, proxy_port=port)
        clip = await _probe(source)
        if clip.duration > 90:
            raise ParseError("动图时长超过 90 秒。")
        # X wraps GIFs in MP4. Review the source too, before any frames are
        # discarded when the output frame rate is reduced for QQ.
        from .screening import screen_attachment
        await screen_attachment(source, "gif_source")
        for edge, fps in ((600, 15), (400, 10), (280, 8)):
            filters = (f"fps={fps},scale=w='min(iw,{edge})':h='min(ih,{edge})':"
                       "force_original_aspect_ratio=decrease:flags=lanczos,split[a][b];"
                       "[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1")
            await _run("ffmpeg", "-nostdin", "-y", "-xerror", *_INPUT, "-i", source,
                       "-filter_complex", filters, "-an", "-loop", "0",
                       "-fs", str(_IMAGE_LIMIT + 1), dest, timeout=45)
            if dest.stat().st_size <= _IMAGE_LIMIT:
                return await asyncio.to_thread(_checked_image, dest.read_bytes(), True)
        raise ParseError("GIF 压缩后仍超过 10 MiB。")


async def sample_frames(video: Path, job: Path) -> list[Path]:
    """Seek inside the clip, never at EOF. Do not send these frames to the group."""
    frames = []
    try:
        async with asyncio.timeout(15):
            clip = await _probe(video)
            count = min(6, max(1, math.ceil(clip.duration / 3)))
            for i in range(count):
                frame = job / f"frame-{i + 1}.jpg"
                position = (i + 0.5) * clip.duration / count
                await _run(
                    "ffmpeg", "-nostdin", "-y", "-ss", f"{position:.6f}", *_INPUT,
                    "-i", video, "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=640:-2",
                    "-q:v", "3", "-update", "1", frame, timeout=8,
                )
                if frame.is_file() and frame.stat().st_size:
                    frames.append(frame)
        if not frames:
            raise ParseError("未能提取视频画面。")
        return frames
    except ParseError:
        raise
    except Exception:
        raise ParseError("视频抽帧失败。") from None
