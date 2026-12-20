"""Only accept direct, unambiguous status links. Never follow shared URLs."""
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

_HOSTS = {prefix + site for prefix in ("", "www.", "mobile.")
          for site in ("x.com", "twitter.com")}
_PATH = re.compile(r"/(?:[A-Za-z0-9_]{1,15}|i/web)/status/"
                   r"([1-9][0-9]{0,18})(?:/(?:photo|video)/[1-9][0-9]*)?/?")
_URL = re.compile(r"""(?<![a-zA-Z0-9_])https?://[^\s<>"'，。！？；：、【】（）《》“”]+""", re.I)
_CARD_KEYS = ("qqdocurl", "jumpUrl", "jump_url", "url", "targetUrl")


def post_id(url: str) -> str | None:
    if not url or len(url) > 4096 or any(ord(c) < 33 for c in url):
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in _HOSTS:
        return None
    match = _PATH.fullmatch(parsed.path)
    return match[1] if match else None


def canonical(pid: str) -> str:
    if not re.fullmatch(r"[1-9][0-9]{0,18}", pid):
        raise ValueError("invalid post id")
    return f"https://x.com/i/web/status/{pid}"


def _card_urls(data: dict) -> Iterable[str]:
    meta = data.get("meta")
    parts = [data]
    if isinstance(meta, dict):
        parts.extend(v for v in meta.values() if isinstance(v, dict))
    for part in parts:
        for key in _CARD_KEYS:
            value = part.get(key)
            if isinstance(value, str):
                yield value.strip()


def extract_ids(parts: Iterable[str | dict]) -> list[str]:
    found = []
    for part in parts:
        if isinstance(part, str):
            urls = (m[0].rstrip(".,!?;:)]}~") for m in _URL.finditer(part))
        elif isinstance(part, dict):
            urls = _card_urls(part)
        else:
            continue
        for url in urls:
            pid = post_id(url)
            if pid and pid not in found:
                found.append(pid)
                if len(found) == 3:
                    return found
    return found
