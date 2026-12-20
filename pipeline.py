"""An isolated parse job per link; never sends outside the originating event."""
import asyncio
import os
import tempfile
import time
from pathlib import Path

from .delivery import MAPPED_LIMIT, SMALL_LIMIT, format_messages, review, transport
from .links import extract_ids, post_id
from .models import ContentBlocked, PageRefused, ParseError, Post
from .moderation import REFUSAL, check_text, keyword_policy
from .screening import screen_attachment
from .storage import Job, Store


def profile_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local") / "AstrBotX" / "profile"


def allowed(event, config) -> bool:
    group = str(event.get_group_id() or "")
    platform = config.get("platform_id", "")
    groups = config.get("groups") or []
    return bool(
        event.get_platform_name() == "aiocqhttp"
        and group.isdigit() and isinstance(groups, list) and group in {str(g).strip() for g in groups}
        and (not platform or platform == event.get_platform_id())
        and str(event.get_sender_id()) != str(event.get_self_id())
    )


async def send_text(event, text):
    await event.send(event.plain_result(text).use_t2i(False).use_markdown(False))


class Pipeline:
    def __init__(self, context, config, root: Path, video_type, logger, image_type=None):
        self.context = context
        self.config = config
        self.store = Store(root)
        self.video_type = video_type
        self.image_type = image_type
        self.log = logger
        self._browser = asyncio.Lock()
        self._running = set()
        self._recent = {}

    async def handle(self, event, parts):
        if not allowed(event, self.config):
            return
        result = None
        for pid in extract_ids(parts):
            key = (event.get_platform_id(), str(event.get_group_id()), pid)
            now = time.monotonic()
            self._recent = {k: v for k, v in self._recent.items() if v > now}
            if key in self._recent or key in self._running:
                continue
            if len(self._running) >= 3:
                await send_text(event, "X 解析任务较多，请稍后再发。")
                return False
            self._running.add(key)
            try:
                with keyword_policy(self.config.get("blocked_keywords", [])):
                    delivered = await self._process(event, pid)
                if delivered is False:
                    result = False
                else:
                    self._recent[key] = time.monotonic() + 60
                    if result is None:
                        result = True
            except Exception as exc:
                result = False
                # A failed send might already have reached the user. Avoid duplicate sends.
                self.log.warning("X 处理或投递失败 (%s)", type(exc).__name__)
            finally:
                self._running.discard(key)
        return result

    async def _read(self, pid: str, job: Job, mode: str, staging: Path) -> Post:
        channel = self.config.get("channel", "chrome")
        if mode == "browser":
            from .browser import fetch_browser
            async with self._browser:
                try:
                    async with asyncio.timeout(45):
                        return await fetch_browser(pid, profile_dir(), staging, channel)
                except PageRefused:
                    job.note("page_http_403")
                    if self.config.get("public_embed") is not True:
                        raise
            from .embed import read_public
            post = await read_public(pid, self.config.get("media_proxy_port", 0))
        elif mode == "api":
            from .api import fetch_post
            post = await fetch_post(pid, os.environ.get("X_BEARER_TOKEN", ""))
        else:
            raise ParseError("请检查解析模式配置。")
        return post

    async def _process(self, event, pid: str):
        mode = self.config.get("mode", "diagnostic")
        if mode == "diagnostic" or self.config.get("allow_repost") is not True:
            # Without permission to inspect the post we must not echo its URL.
            await send_text(event, f"已识别 X 帖子 ID {pid}")
            return True
        with self.store.new(pid) as job:
            job.note("received")
            phase = "read"
            try:
                # No unreviewed files enter the shared downloads folder. A block
                # on the very last attachment discards the entire pending post.
                with tempfile.TemporaryDirectory(prefix="pending-", dir=job.private) as td:
                    staging = Path(td)
                    post = await self._read(pid, job, mode, staging)
                    if post.id != pid or post_id(post.url) != pid:
                        raise ParseError("无法确认主帖身份。")
                    check_text(post.author, post.text)
                    phase = "screening"
                    paths = await self._stage(job, post, staging)
                    job.note("approved", media=len(paths))
                    attachments = self._publish(job, post, paths, staging)
            except ContentBlocked as exc:
                details = {"reason": exc.reason}
                if exc.kind:
                    details["kind"] = exc.kind
                if exc.reason == "visual_sequence":
                    details.update(frames=exc.frames, confirmed=exc.confirmed)
                job.note("blocked", **details)
                # Stop later handlers from fetching the same link in this event.
                stop = getattr(event, "stop_event", None)
                if callable(stop):
                    stop()
                await send_text(event, REFUSAL)
                return False
            except Exception as exc:
                job.note(phase + "_error", error=type(exc).__name__)
                self.log.warning("X %s 失败 (%s)", phase, type(exc).__name__)
                if phase == "read":
                    reason = str(exc) if isinstance(exc, ParseError) else "读取帖子失败，请稍后再试。"
                else:
                    reason = "帖子或附件未能完成审核，暂不转发。"
                await send_text(event, reason)
                return False

            if post.source != "browser":
                try:
                    from .browser import render_card
                    async with asyncio.timeout(15):
                        await render_card(post, job.private, self.config.get("channel", "chrome"))
                except Exception as exc:
                    self.log.warning("X 本地复核图生成失败 (%s)", type(exc).__name__)
            job.save(post)
            job.note("parsed", source=post.source, media=len(post.media),
                     screenshot=any((job.private / n).is_file() for n in ("post.png", "card.png")))
            try:
                for text in format_messages(post):
                    await send_text(event, text)
            except Exception as exc:
                job.note("text_error", error=type(exc).__name__)
                raise
            job.note("text_submitted")
            first = None
            for item, path in attachments:
                video = item.kind == "video"
                stage = "video" if video else "image"
                try:
                    if video:
                        await self._video(event, job, item, path)
                        first = first or path
                    else:
                        component = await asyncio.to_thread(lambda: self.image_type(path.read_bytes()))
                        await event.send(event.chain_result([component]))
                    job.note(stage + "_submitted", index=item.index, kind=item.kind, size=path.stat().st_size)
                except Exception as exc:
                    job.note(stage + "_error", index=item.index, error=type(exc).__name__)
                    self.log.warning("X %s 投递失败 (%s)", stage, type(exc).__name__)
                    label = {"animated_gif": "GIF", "photo": "图片", "video": "视频"}[item.kind]
                    await send_text(event, f"{label} {item.index}：投递失败。")
            if self.config.get("review") is True:
                await self._comment(event, post, job, first)
            job.note("finished")
            return True

    async def _stage(self, job, post, staging):
        from .media import prepare_image, prepare_video, resolve_players

        port = self.config.get("media_proxy_port", 0)
        if post.source == "browser":
            await resolve_players(post, port)
        cap = MAPPED_LIMIT if self.config.get("mapped_video") is True else SMALL_LIMIT
        paths = []
        incomplete = bool(post.unavailable_images or post.unavailable_videos)
        for number, item in enumerate(post.media, 1):
            try:
                async with asyncio.timeout(180):
                    if item.kind == "video":
                        if post.source == "browser" and not (item.urls or item.hls_url):
                            raise ParseError("无法确认媒体地址。")
                        folder = staging / f"v{item.index}"
                        folder.mkdir()
                        opts = {"proxy_port": port} if port else {}
                        path = await prepare_video(post, item, folder, cap, **opts)
                    elif item.kind in ("photo", "animated_gif"):
                        raw = await prepare_image(post, item, port)
                        ext = {b"GIF8": "gif", b"\x89PNG": "png", b"RIFF": "webp"}.get(raw[:4], "jpg")
                        path = staging / f"image-{number}.{ext}"
                        await asyncio.to_thread(path.write_bytes, raw)
                        del raw
                    else:
                        raise ParseError("无法识别附件类型。")
            except ContentBlocked:
                raise
            except Exception as exc:
                # Finish checking the remaining items, including later warnings.
                job.note("attachment_error", index=number, kind=item.kind, error=type(exc).__name__)
                incomplete = True
                continue
            frames = await screen_attachment(path, item.kind)
            job.note("screened", index=number, kind=item.kind, frames=frames)
            paths.append(path)
        if incomplete or len(paths) != len(post.media):
            raise ParseError("未能审核全部附件。")
        return paths

    def _publish(self, job, post, paths, staging):
        shot = staging / "post.png"
        if shot.is_file():
            shot.replace(job.private / shot.name)
        ready = []
        for item, path in zip(post.media, paths, strict=True):
            if item.kind == "video":
                if not self.config.get("send_video", True):
                    continue
                folder = job.public / f"v{item.index}"
                folder.mkdir()
                dest = folder / "video.mp4"
            else:
                if not self.config.get("send_images", True):
                    continue
                dest = job.private / path.name
            ready.append((item, path.replace(dest)))
        return ready

    async def _video(self, event, job, item, path):
        job.note("video_ready", index=item.index, size=path.stat().st_size)
        mapped = self.config.get("mapped_video") is True
        callback = bool(self.context.get_config().get("callback_api_base"))
        payload = await asyncio.to_thread(transport, path, self.store.downloads, mapped, callback)
        component = self.video_type(file=payload, path=str(path))
        await event.send(event.chain_result([component]))

    async def _comment(self, event, post, job, video):
        frames = []
        if video and self.config.get("vision") is True:
            try:
                from .media import sample_frames
                async with asyncio.timeout(25):
                    frames = await sample_frames(video, job.private)
            except Exception as exc:
                self.log.warning("X 抽帧失败 (%s)", type(exc).__name__)
        try:
            job.note("review_started", frames=len(frames))
            async with asyncio.timeout(40):
                comment = await review(self.context, event, post, frames)
            if comment:
                check_text(comment)
                job.note("review_generated", characters=len(comment))
                await send_text(event, comment)
                job.note("review_submitted")
            else:
                job.note("review_skipped")
        except Exception as exc:
            job.note("review_error", error=type(exc).__name__)
            self.log.warning("X 点评失败 (%s)", type(exc).__name__)
