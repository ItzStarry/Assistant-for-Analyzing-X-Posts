"""Data shared by the X readers and the delivery pipeline."""
from dataclasses import dataclass, field

Count = int | str | None


class ParseError(Exception):
    """Only pass short, user-safe descriptions without upstream error details."""


class ContentBlocked(ParseError):
    """A moderation decision. Never include source material in the exception."""

    def __init__(self, reason="unspecified", *, kind=None, frames=0, confirmed=0):
        super().__init__()
        self.reason = reason if reason in {
            "platform", "text", "ocr", "visual_frame", "visual_sequence"
        } else "unspecified"
        self.kind = kind if kind in {"photo", "video", "gif_source", "animated_gif"} else None
        self.frames = frames
        self.confirmed = confirmed


class PageRefused(ParseError):
    """The main document itself returned 403, before any post was visible."""


@dataclass(slots=True)
class Media:
    urls: tuple[str, ...]
    index: int = 1
    hls_url: str = ""
    kind: str = "video"  # photo, animated_gif or video
    poster: str = field(default="", compare=False, repr=False)


@dataclass(slots=True)
class Post:
    id: str
    url: str
    author: str
    text: str
    views: Count = None
    likes: Count = None
    reposts: Count = None
    quotes: Count = None
    media: list[Media] = field(default_factory=list)
    created_at: str = ""
    unavailable_videos: int = 0
    source: str = "api"
    unavailable_images: int = 0
