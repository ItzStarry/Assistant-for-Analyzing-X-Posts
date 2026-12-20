"""CPU-only review of the actual bytes awaiting delivery. Never call a web API."""
import asyncio
import hashlib
import json
import math
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

from .models import ContentBlocked

_MODEL = Path(__file__).with_name("image-safety-classifier-xs.onnx")
_SHA256 = "8c28c49d9075f3ad15ebdc2961f02d5b3f99be944815b848b49c9f0e6f3fb689"
_WINDOWS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_BATCH = 4
# A single frame is unusually noisy at 224x224.  After real normal posts were
# blocked, the worst ordinary anime, food and costume frames still scored 0.88
# (adult) and 0.69 (gore), and up to 19% of their frames survived a four-scale
# recheck.  Require either one near-certain frame or sustained evidence.
_STRONG_GORE = 0.90
_STRONG_ADULT = 0.90
_SEQUENCE_RISK_SHARE = 0.25
_SEQUENCE_MIN_FRAMES = 2
# Only re-evaluate weak adult predictions on animations. A non-majority
# "safe" vote is not necessarily a majority vote for either risk class.
_GIF_BORDERLINE = 0.60


@lru_cache(maxsize=1)
def _model():
    import onnxruntime as ort

    weights = _MODEL.read_bytes()
    if hashlib.sha256(weights).hexdigest() != _SHA256:
        raise RuntimeError("Invalid local image classifier")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(weights, opts, providers=["CPUExecutionProvider"])


def _predict(frames):
    import numpy as np

    # This particular graph includes normalization and softmax. RGB input is
    # float32 [0,255]. Output order is NSFL (gore), NSFW (adult), SFW.
    batch = np.stack(frames).astype(np.float32).transpose(0, 3, 1, 2)
    scores = _model().run(["probabilities"], {"image": batch})[0]
    if (scores.shape != (len(frames), 3) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)
            or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-4)):
        raise RuntimeError("Invalid moderation result")
    return scores


def _frame_view(rgb):
    """Fit the whole frame inside the classifier's square without stretching it.

    A direct resize to 224x224 distorts wide and portrait pictures, and that
    distortion caused the classifier to reject plainly normal GIFs and videos.
    White letterboxing keeps the original aspect ratio while presenting the
    whole frame.
    """
    from PIL import Image, ImageOps

    return ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BILINEAR, color="white")


def _confirmed(frame, *, borderline_adult=None):
    """Recheck full frames, including the original scale for an ambiguous GIF."""
    from PIL import Image, ImageOps

    image = Image.fromarray(frame)
    views = [ImageOps.expand(image.resize((edge, edge), Image.Resampling.BILINEAR),
                             (224 - edge) // 2, fill="white")
             for edge in (192, 176, 168, 160)]
    if borderline_adult is not None:
        views.append(ImageOps.mirror(image))
    scores = _predict(views)
    votes = scores[:4]
    if borderline_adult is not None and (scores[:, 0].max() >= 0.50 or scores[:, 1].max() >= 0.85):
        return True
    safe_views = int((votes[:, 2] > 0.50).sum())
    if (
        safe_views >= 3
        and votes[:, 2].mean() >= 0.55
        and (votes[:, 0].max() < 0.10 or (borderline_adult is not None and safe_views == 4))
        and votes[:, 1].max() < 0.85
    ):
        return False
    if borderline_adult is None:
        return True
    # White margins at four similar scales can all bias a small sticker in
    # the same direction. Check agreement without adding any more padding.
    return borderline_adult >= 0.50 and scores[4, 1] >= 0.50


def _enough_evidence(confirmed, count):
    """Motion media need more than one noisy frame before the whole post is blocked."""
    return (count > 0 and confirmed >= _SEQUENCE_MIN_FRAMES
            and confirmed / count >= _SEQUENCE_RISK_SHARE)


def _check_batch(frames, *, sequence=False, gif=False):
    """Check a scored batch. Return how many motion frames survived confirmation.

    Static pictures are blocked on one confirmed risky frame. Videos, GIF
    sources and converted GIFs accumulate confirmed frames across the scan and
    are blocked by _enough_evidence. A nearly certain single frame still wins
    immediately. Platform warnings, text and OCR stay independent of this path.
    """
    confirmed = 0
    for frame, (gore, adult, safe) in zip(frames, _predict(frames), strict=True):
        gore, adult, safe = float(gore), float(adult), float(safe)
        if safe > 0.5:
            continue
        if gore >= _STRONG_GORE or adult >= _STRONG_ADULT:
            raise ContentBlocked("visual_frame")
        weak = gif and gore < 0.10 and adult < _GIF_BORDERLINE
        if not _confirmed(frame, borderline_adult=adult if weak else None):
            continue
        if not sequence:
            raise ContentBlocked("visual_frame")
        confirmed += 1
    return confirmed


def _movie(path, stop):
    from PIL import Image
    from .media import _INPUT

    info = subprocess.run(
        ["ffprobe", "-v", "error", *_INPUT, "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate", "-of", "json", path],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=15, creationflags=_WINDOWS, check=True,
    )
    stream = json.loads(info.stdout)["streams"][0]
    w, h = stream["width"], stream["height"]
    scale = min(1, 768 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    num, den = stream["avg_frame_rate"].split("/")
    fps = int(num) / max(1, int(den))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video frame rate")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", *_INPUT,
        "-i", path, "-map", "0:v:0", "-an", "-vf", f"scale={w}:{h}:flags=bilinear",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          stdin=subprocess.DEVNULL, creationflags=_WINDOWS) as proc:
        # Stop a stalled decoder too, including when a worker has been cancelled.
        watchdog = threading.Timer(300, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            while not stop.is_set():
                rgb = proc.stdout.read(w * h * 3)
                if not rgb:
                    break
                if len(rgb) != w * h * 3:
                    raise ValueError("Incomplete video frame")
                yield Image.frombytes("RGB", (w, h), rgb), 1000.0 / fps
            if stop.is_set() or proc.wait(timeout=10):
                raise ValueError("Incomplete video inspection")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


def _pictures(path, stop):
    from PIL import Image, ImageOps, ImageSequence

    with Image.open(path, formats=("PNG", "JPEG", "GIF", "WEBP")) as image:
        for frame in ImageSequence.Iterator(image):
            if stop.is_set() or frame.width * frame.height > 32_000_000:
                raise ValueError("Interrupted or oversize image")
            rgb = ImageOps.exif_transpose(frame).convert("RGB")
            yield rgb, max(1, int(frame.info.get("duration", 100)))


def _scan(path, kind, stop):
    from contextlib import closing
    import numpy as np
    from .ocr import check_image_text

    gif = kind in ("gif_source", "animated_gif")
    sequence = gif or kind == "video"
    frames = _movie(path, stop) if kind in ("video", "gif_source") else _pictures(path, stop)
    batch = []
    count = elapsed = next_text = last_text = 0
    confirmed = 0
    with closing(frames):
        for rgb, duration in frames:
            count += 1
            # Bound memory by batch size even for long posts. Classify every frame.
            batch.append(np.asarray(_frame_view(rgb)))
            if len(batch) == _BATCH:
                confirmed += _check_batch(batch, sequence=sequence, gif=gif)
                batch.clear()
            if elapsed >= next_text:
                check_image_text(rgb)
                next_text = elapsed + 1000
                last_text = count
            elapsed += duration
        if not count or stop.is_set():
            raise ValueError("Empty or incomplete inspection")
        if batch:
            confirmed += _check_batch(batch, sequence=sequence, gif=gif)
        if sequence and _enough_evidence(confirmed, count):
            raise ContentBlocked("visual_sequence", frames=count, confirmed=confirmed)
        if last_text != count:
            check_image_text(rgb)
    return count


async def screen_attachment(path: Path, kind: str) -> int:
    """Finish or cancel all workers before a private staging directory is removed."""
    stop = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(_scan, path, kind, stop))
    try:
        return await asyncio.shield(worker)
    except ContentBlocked as exc:
        raise ContentBlocked(exc.reason, kind=kind, frames=exc.frames, confirmed=exc.confirmed) from None
    except asyncio.CancelledError:
        stop.set()
        await asyncio.gather(worker, return_exceptions=True)
        raise
