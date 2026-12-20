"""Bounded HLS VOD import. The network client handles all URLs, never FFmpeg."""
import asyncio
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from yarl import URL

from .models import ParseError

_INVALID = "无法安全读取这段视频的播放列表。"
_SEGMENTS = (".m4s", ".mp4", ".m4a", ".ts", ".aac", ".cmfv", ".cmfa")


def _url(base: str, value: str, *, playlist=False) -> str:
    if not re.fullmatch(r"[!-~]{1,4096}", value) or "\\" in value:
        raise ParseError(_INVALID)
    try:
        url = urljoin(base, value)
        parsed = urlsplit(url)
    except ValueError:
        raise ParseError(_INVALID) from None
    extensions = (".m3u8",) if playlist else _SEGMENTS
    if (parsed.scheme != "https" or parsed.netloc != "video.twimg.com"
            or not parsed.path.lower().endswith(extensions) or parsed.fragment):
        raise ParseError(_INVALID)
    return url


def _attrs(line: str) -> dict:
    return {key: value.strip('"') for key, value in
            re.findall(r'([A-Z0-9-]+)=("[^"]*"|[^,]+)', line.partition(":")[2])}


async def _parts(session, url: str, remaining: int):
    async with session.get(URL(url, encoded=True), allow_redirects=False) as response:
        if response.status != 200 or (response.content_length or 0) > remaining:
            raise ParseError(_INVALID)
        received = 0
        async for chunk in response.content.iter_chunked(128 * 1024):
            received += len(chunk)
            if received > remaining:
                raise ParseError("分段视频超过下载上限。")
            yield chunk
        if not received or response.content_length not in (None, received):
            raise ParseError(_INVALID)


async def _playlist(session, url: str) -> list[str]:
    raw = bytearray()
    async for chunk in _parts(session, url, 512 * 1024):
        raw.extend(chunk)
    lines = [s.strip() for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if not lines or lines[0] != "#EXTM3U":
        raise ParseError(_INVALID)
    if any(line.startswith(("#EXT-X-KEY:", "#EXT-X-SESSION-KEY:", "#EXT-X-BYTERANGE:",
                            "#EXT-X-DISCONTINUITY", "#EXT-X-GAP", "#EXT-X-PART:"))
           for line in lines):
        raise ParseError("暂不支持加密、分段范围或不连续的播放列表。")
    return lines


def _tracks(lines, base):
    streams = []
    audio = {}
    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF:"):
            attrs = _attrs(line)
            if i + 1 >= len(lines) or lines[i + 1].startswith("#"):
                raise ParseError(_INVALID)
            streams.append((int(attrs.get("BANDWIDTH", "0")), attrs, lines[i+1]))
        if line.startswith("#EXT-X-MEDIA:"):
            attrs = _attrs(line)
            key = attrs.get("GROUP-ID")
            if attrs.get("TYPE") == "AUDIO" and key:
                if key not in audio or attrs.get("DEFAULT") == "YES":
                    audio[key] = attrs.get("URI")
    if not streams:
        return None
    _, attrs, video = max(streams, key=lambda s: s[0])
    tracks = [_url(base, video, playlist=True)]
    group = attrs.get("AUDIO")
    if group and group not in audio:
        raise ParseError(_INVALID)
    if audio.get(group):
        tracks.append(_url(base, audio[group], playlist=True))
    return tracks


def _segments(lines, base):
    if "#EXT-X-ENDLIST" not in lines:
        raise ParseError("只支持已结束的点播视频。")
    pieces, init = [], None
    for line in lines:
        if line.startswith("#EXT-X-MAP:"):
            attrs = _attrs(line)
            if "BYTERANGE" in attrs or init or pieces:
                raise ParseError(_INVALID)
            init = _url(base, attrs.get("URI", ""))
        elif not line.startswith("#"):
            pieces.append(_url(base, line))
    if not 1 <= len(pieces) <= 500:
        raise ParseError(_INVALID)
    ext = urlsplit(pieces[0]).path.lower()
    fmt = "mpegts" if ext.endswith(".ts") else "aac" if ext.endswith(".aac") else "mov"
    return fmt, ([init] if init else []) + pieces


async def download_hls(session, url: str, target: Path, limit: int, run) -> None:
    master = _url("", url, playlist=True)
    top = await _playlist(session, master)
    tracks = _tracks(top, master)
    local = [target.with_name("stream.part"), target.with_name("sound.part")]
    opened = []
    remaining = limit
    args = []
    try:
        for i, track in enumerate(tracks or [master]):
            playlist = await _playlist(session, track) if tracks else top
            fmt, pieces = _segments(playlist, track)
            with local[i].open("xb") as stream:
                opened.append(local[i])
                for piece in pieces:
                    async for chunk in _parts(session, piece, remaining):
                        remaining -= len(chunk)
                        await asyncio.to_thread(stream.write, chunk)
            args.extend(["-protocol_whitelist", "file", "-f", fmt, "-max_streams", "16"])
            if fmt == "mov":
                args.extend(["-enable_drefs", "0"])
            args.extend(["-i", local[i]])
        await run("ffmpeg", "-nostdin", "-n", "-xerror", *args, "-map", "0:v:0",
                  "-map", "1:a:0" if len(opened) == 2 else "0:a:0?", "-c", "copy",
                  "-fs", str(limit + 1), "-f", "mp4", target, timeout=35)
        if target.stat().st_size > limit:
            raise ParseError("分段视频超过下载上限。")
    finally:
        for part in opened:
            part.unlink(missing_ok=True)
