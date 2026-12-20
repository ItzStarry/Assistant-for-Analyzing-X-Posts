"""Rehearse a group share on local fixtures. No external calls or login."""
import argparse
import asyncio
import base64
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from playwright.async_api import BrowserType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plugin_src import browser, media, pipeline
from tests.test_browser import ID, URL, HIGH, article, document
from tests.test_pipeline import Event

HTML = document("""
<style>
body{font:18px/1.6 system-ui,sans-serif;color:#18364b}
article{border:1px solid #b9cbd6;border-radius:15px;padding:24px;margin:14px}
a{color:#19668a;text-decoration:none}time{font-size:14px;color:#637586}
[data-testid=tweetText]{padding:14px 0 18px;font-size:20px}
[role=group]{display:flex;justify-content:space-between;margin-top:18px;color:#116257}
[data-testid=videoComponent]{color:white;background:#204963;padding:20px;border-radius:10px}
</style>""" + article(body="离线演示：请核对测试画面的色块和声音。", extra=f"""
<div data-testid="videoComponent"><source src="{HIGH}">本地模拟视频　00:02</div>
<div role="group" aria-label="2 reposts, 3 quotes, 4 likes, 120 views">
<span>浏览 120</span><span>点赞 4</span><span>转帖 2</span><span>引用 3</span>
</div>""") + article("654321", "这条回复不应出现在截图内。"))


async def run(out: Path, channel: str):
    real_launch = BrowserType.launch_persistent_context
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        profile = temp / "profile"
        profile.mkdir()
        source = temp / "sample.mp4"
        await asyncio.to_thread(subprocess.run, [
            "ffmpeg","-nostdin","-v","error","-f","lavfi","-i","testsrc2=size=640x360:rate=25",
            "-f","lavfi","-i","sine=frequency=440","-t","2","-c:v","libx264","-pix_fmt",
            "yuv420p","-c:a","aac","-movflags","+faststart",str(source)
        ], check=True)

        async def fixture(route):
            if route.request.url == URL and route.request.is_navigation_request():
                await route.fulfill(content_type="text/html; charset=UTF-8", body=HTML)
            else:
                await route.abort()

        async def launch(engine, *args, **kwargs):
            ctx = await real_launch(engine, *args, offline=True, **kwargs)
            await ctx.route("**/*", fixture)
            return ctx

        async def sample(post, attachment, target, limit):
            assert post.id == ID and attachment.urls == (HIGH,)
            shutil.copyfile(source, target)

        fake = Event()
        config = dict(mode="browser", groups=["100"], allow_repost=True, channel=channel)
        app = pipeline.Pipeline(SimpleNamespace(get_config=lambda: {}), config,
                                temp / "runtime", SimpleNamespace, logging.getLogger("demo"))
        with patch.object(BrowserType,"launch_persistent_context",launch), \
                patch.object(pipeline, "profile_dir", return_value=profile), \
                patch.object(media, "_download", side_effect=sample):
            await app.handle(fake, [URL, "https://twitter.com/Alice/status/" + ID])
            await app.handle(fake, [URL])
        assert len(fake.messages) == 2 and hasattr(fake.messages[1], "file"), "未得到文字和视频"
        article_text, video = fake.messages
        record = next(app.store.jobs.glob("*/post.json"))
        data = json.loads(record.read_text(encoding="utf-8"))
        assert [data[k] for k in ("views", "likes", "reposts", "quotes")] == [120,4,2,3]
        assert data["video_count"] == 1 and "这条回复" not in article_text
        out.mkdir(parents=True, exist_ok=True)
        (out / "message.txt").write_text(article_text, encoding="utf-8")
        (out / "video.mp4").write_bytes(base64.b64decode(video.file.removeprefix("base64://")))
        shutil.copyfile(record.parent / "post.png", out / "post.png")
        shutil.copyfile(record, out / "post.json")
        print("离线演练成功，未连接 X、QQ 或大模型。样本输出目录", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel", default="chrome", choices=["chrome","chromium"])
    args = cli.parse_args()
    asyncio.run(run(ROOT / "dist" / "offline-demo", args.channel))
