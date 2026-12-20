"""Two-hour, plugin-owned storage. Only videos are in the optional shared tree."""
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .models import Post

_LIFETIME = 7200
_JOB = re.compile(r"[1-9][0-9]{0,18}-[a-f0-9]{32}")
_PRIVATE = {".owned", "post.json", "post.png", "card.png", "status.jsonl"} | {
    f"frame-{n}.jpg" for n in range(1, 7)
}
_PUBLIC = {"source.part", "convert.mp4", "video.mp4", "stream.part", "sound.part"}


def _direct(path: Path) -> bool:
    return not path.is_symlink() and not path.is_junction()


@dataclass(frozen=True)
class Job:
    private: Path
    public: Path

    def note(self, stage: str, **fields):
        # Only stage names, error classes and counts. Never messages or signed URLs.
        entry = dict(at=datetime.now().astimezone().isoformat(timespec="seconds"),
                     stage=stage, **fields)
        try:
            with (self.private / "status.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def save(self, post: Post):
        data = {k: getattr(post, k) for k in (
            "id", "url", "author", "text", "views", "likes", "reposts", "quotes",
            "created_at",
        )}
        data.update(source=post.source, collected_at=datetime.now().astimezone().isoformat(),
                    video_count=sum(m.kind == "video" for m in post.media) + post.unavailable_videos,
                    photo_count=sum(m.kind == "photo" for m in post.media),
                    gif_count=sum(m.kind == "animated_gif" for m in post.media),
                    unavailable_images=post.unavailable_images)
        (self.private / "post.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )


class Store:
    def __init__(self, root: Path):
        self.jobs, self.downloads = root / "jobs", root / "downloads"
        self.active: set[str] = set()
        for directory in (root, self.jobs, self.downloads):
            if not _direct(directory):
                raise ValueError("unexpected data path link")
            directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def new(self, pid: str):
        name = f"{pid}-{uuid4().hex}"
        if not _JOB.fullmatch(name):
            raise ValueError("invalid post id")
        job = Job(self.jobs / name, self.downloads / name)
        job.private.mkdir()
        owner = job.private / ".owned"
        owner.touch(exist_ok=False)
        self.active.add(name)
        try:
            job.public.mkdir()
            yield job
        finally:
            self.active.discard(name)
            if owner.is_file() and _direct(owner):
                owner.touch()

    def cleanup(self, now: float | None = None) -> int:
        cutoff = (time.time() if now is None else now) - _LIFETIME
        removed = 0
        if not all(_direct(d) for d in (self.jobs, self.downloads)):
            return 0
        for private in self.jobs.iterdir():
            if not _JOB.fullmatch(private.name) or private.name in self.active:
                continue
            try:
                removed += self._expire(private, cutoff)
            except OSError:
                # Windows can still have an outstanding handle. Try again next pass.
                continue
        return removed

    def _expire(self, private: Path, cutoff: float) -> int:
        public = self.downloads / private.name
        marker = private / ".owned"
        if not _direct(private) or not _direct(public) or not private.is_dir():
            return 0
        if not _direct(marker) or not marker.is_file() or marker.stat().st_mtime > cutoff:
            return 0
        files, dirs = [], []
        for item in private.iterdir():
            image = re.fullmatch(r"image-[1-9][0-9]*\.(?:jpg|gif|png|webp)", item.name)
            if (item.name not in _PRIVATE and not image) or not _direct(item) or not item.is_file():
                return 0
            if item != marker:
                files.append(item)
        if public.exists():
            for sub in public.iterdir():
                if not re.fullmatch(r"v[1-9][0-9]*", sub.name) or not _direct(sub) or not sub.is_dir():
                    return 0
                for item in sub.iterdir():
                    if item.name not in _PUBLIC or not _direct(item) or not item.is_file():
                        return 0
                    files.append(item)
                dirs.append(sub)
            dirs.append(public)
        if any(f.stat().st_mtime > cutoff for f in files) or private.name in self.active:
            return 0
        for f in files:
            f.unlink()
        for directory in dirs:
            directory.rmdir()
        marker.unlink()
        private.rmdir()
        return 1
