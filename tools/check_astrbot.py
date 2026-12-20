"""Exercise the packaged plugin against an installed AstrBot SDK in a disposable root.

Run with the Launcher interpreter. No bot is started or QQ message transmitted.
"""
import argparse
import asyncio
import base64
import io
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

NAME = "astrbot_plugin_x_parser"


async def check_wake(event_cls, handler, cfg, group):
    """Exercise actual SDK matching and agent dispatch, without network or DB."""
    from astrbot.api import message_components as c
    from astrbot.api.event import AstrMessageEvent
    from astrbot.core.platform.message_type import MessageType
    from astrbot.core.pipeline.waking_check.stage import WakingCheckStage, SessionPluginManager
    from astrbot.core.pipeline.process_stage.stage import ProcessStage
    from astrbot.core.star.star_handler import star_handlers_registry

    second = group + "1"
    link = "https://x.com/wake/status/310"
    class WakeEvent(event_cls):
        get_extra = AstrMessageEvent.get_extra
        set_extra = AstrMessageEvent.set_extra
        get_message_type = lambda self: MessageType.GROUP_MESSAGE
        is_button_interaction = lambda self: False
        get_button_interaction = lambda self: None
        is_private_chat = lambda self: False
        get_result = lambda self: None
        get_messages = lambda self: self.pieces
        is_wake = is_at_or_wake_command = _has_send_oper = call_llm = False

        def __init__(self, *pieces, origin=second):
            super().__init__(origin)
            self.stop_event = Mock()
            self.pieces = list(pieces)
            self.message_str = "".join(p.text for p in pieces if isinstance(p, c.Plain))
            self._extras = {}

        async def send(self, result):
            raise AssertionError("A routing filter attempted to send a message")

    agent_calls = []
    async def dispatch(event):
        agent_calls.append(event)
        yield

    wake, process = WakingCheckStage(), ProcessStage()
    ctx = SimpleNamespace(astrbot_config=dict(platform_settings={}, admins_id=[],
                          wake_prefix=["/"], provider_settings={"enable": True}),
                          db_helper=None, astrbot_config_id="offline")
    await wake.initialize(ctx)
    wake._umo_auto_name_recorder = Mock()
    process.ctx = ctx
    process.agent_sub_stage = SimpleNamespace(process=dispatch)

    with patch.object(star_handlers_registry, "get_handlers_by_event_type", return_value=[handler]), \
            patch.object(SessionPluginManager, "filter_handlers_by_session",
                         side_effect=lambda event, handlers: handlers):
        outside = WakeEvent(c.Plain(link))
        await wake.process(outside)
        assert not outside.is_wake and not outside.get_extra("activated_handlers")
        cfg["groups"] = [group, second]
        for parts in ([c.Plain("普通消息")], [c.Reply(id="3", chain=[c.Plain(link)])],
                      [c.Plain("https://x.com.evil/test/status/123")]):
            ordinary = WakeEvent(*parts)
            await wake.process(ordinary)
            assert not ordinary.is_wake and not ordinary.get_extra("activated_handlers")
        for group_id in (group, second):
            for parts in ([c.At(qq="1"), c.Plain("你好")], [c.Plain("/你好")],
                          [c.At(qq="1"), c.Plain("哪本书更适合入门")],
                          [c.At(qq="1"), c.Plain("1")]):
                chat = WakeEvent(*parts, origin=group_id)
                await wake.process(chat)
                assert chat.is_at_or_wake_command and not chat.get_extra("activated_handlers")
                chat.stop_event.assert_not_called()
                async for _ in process.process(chat):
                    pass
                assert agent_calls.pop() is chat
            for piece in (c.Plain(link), c.Share(url=link, title="X"),
                          c.Json(data={"meta":{"news":{"jumpUrl":link}}})):
                match = WakeEvent(piece, origin=group_id)
                await wake.process(match)
                assert match.is_wake and match.get_extra("activated_handlers") == [handler]
        cfg["groups"] = [group]
    print("OK: SDK wake filters, two groups, ordinary messages, @/prefix agent dispatch, X shares")


async def check(root: Path, package: Path, local=None, verify_screening=False) -> None:
    dest = root / "data" / "plugins" / NAME
    dest.mkdir(parents=True)
    # Preflight a flat archive before using the host's actual upload extractor.
    with ZipFile(package) as archive:
        for member in archive.namelist():
            if Path(member).name != member or ":" in member:
                raise ValueError("Unexpected archive path")
            if member in (".", "..") or member.startswith("."):
                raise ValueError("Unexpected archive member")

    from astrbot.api import AstrBotConfig
    from astrbot.api import message_components as c
    from astrbot.api.event import AstrMessageEvent
    from astrbot.core.star.star import star_map
    from astrbot.core.star.star_handler import star_handlers_registry
    from astrbot.core.star.star_manager import PluginManager
    from astrbot.core.star.updater import _PluginUpdater
    from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import AiocqhttpMessageEvent

    scratch = root / "uploaded.zip"
    shutil.copyfile(package, scratch)
    _PluginUpdater()._extract_plugin_archive(str(scratch), str(dest))
    m = importlib.import_module(f"data.plugins.{NAME}.main")
    meta = PluginManager._load_plugin_metadata(str(dest))
    assert meta.name == NAME and star_map[m.__name__].star_cls_type is m.XParser
    handler, = star_handlers_registry.get_handlers_by_module_name(m.__name__)
    schema = PluginManager._load_plugin_config_schema(str(dest / "_conf_schema.json"))
    cfg = AstrBotConfig(config_path=str(root / "data" / "config" / "trial.json"), schema=schema)
    assert cfg["groups"] == [] and cfg["mode"] == "diagnostic"
    if local:
        # Rehearse routing only. Never copy credentials or enable the network here.
        supplied = json.loads(local.read_text(encoding="utf-8-sig"))
        assert len(supplied["groups"]) == 1 and supplied["platform_id"]
        group = str(supplied["groups"][0])
        platform = supplied["platform_id"]
    else:
        group, platform = "123", "demo"

    sent = []
    class Event:
        plain_result = AstrMessageEvent.plain_result
        chain_result = AstrMessageEvent.chain_result
        get_platform_name = lambda self: "aiocqhttp"
        get_platform_id = lambda self: self.platform
        get_group_id = lambda self: self.group
        def __init__(self, origin=group, instance=platform):
            self.platform, self.group = instance, origin
        get_sender_id = lambda self: "2"
        get_self_id = lambda self: "1"
        def get_messages(self):
            return [
                c.Reply(id="3", chain=[c.Plain("https://x.com/a/status/321")]),
                c.Plain("群友分享 https://twitter.com/abc/status/4321?x=3"),
                c.Json(data={"meta": {"detail_1": {"qqdocurl": "https://x.com/abc/status/6543"}}}),
            ]
        async def send(self, result):
            sent.extend(await AiocqhttpMessageEvent._parse_onebot_json(result))

    bot = m.XParser(SimpleNamespace(get_config=lambda: {}), cfg)
    assert bot.pipeline.store.jobs.is_relative_to(root)
    await bot.initialize()
    try:
        await bot.parse_x(Event())
        assert not sent
        cfg["groups"] = [group]
        cfg["platform_id"] = platform
        await check_wake(Event, handler, cfg, group)
        await bot.parse_x(Event(origin="0"))
        await bot.parse_x(Event(instance="other-" + platform))
        assert not sent
        await bot.parse_x(Event())
        await bot.parse_x(Event())
        assert [s["data"]["text"] for s in sent] == [
            "已识别 X 帖子 ID 4321", "已识别 X 帖子 ID 6543"]
        await Event().send(Event().chain_result([c.Video(file="base64://YQ==")]))
        assert sent[-1]["type"] == "video" and sent[-1]["data"]["file"] == "base64://YQ=="
        # Check byte preservation through the installed OneBot adapter.
        from PIL import Image
        red = Image.new("RGB", (12, 12), "red")
        blue = Image.new("RGB", (12, 12), "blue")
        for fmt, opts in (("PNG", {}), ("GIF", dict(save_all=True, append_images=[blue],
                                                     loop=0, duration=100))):
            buf = io.BytesIO()
            red.save(buf, format=fmt, **opts)
            raw = buf.getvalue()
            part = bot.pipeline.image_type(raw)
            await Event().send(Event().chain_result([part]))
            assert sent[-1]["type"] == "image"
            assert sent[-1]["data"]["file"] == "base64://" + base64.b64encode(raw).decode()
        # A real handler returning False must not serialize the boolean, the
        # source URL, the body, or a persona response as a second message.
        class BlockedEvent(Event):
            stopped = False

            def get_messages(self):
                return [c.Plain("https://x.com/demo/status/812")]

            def stop_event(self):
                self.stopped = True

        evt = BlockedEvent()
        cfg["mode"] = "api"
        cfg["allow_repost"] = cfg["review"] = True
        mod = importlib.import_module(f"data.plugins.{NAME}.models")
        fixture = mod.Post("812", "https://x.com/demo/status/812", "@demo", "18+")
        sent.clear()
        with patch.object(bot.pipeline, "_read", return_value=fixture):
            assert await bot.parse_x(evt) is False
        assert evt.stopped and len(sent) == 1
        assert sent[0]["type"] == "text" and sent[0]["data"]["text"] == "你的我不会照做"
        if verify_screening:
            cfg["review"] = False
            media = importlib.import_module(f"data.plugins.{NAME}.media")
            fixture.source = "browser"
            fixture.text = "test"
            fixture.media = [mod.Media(("local",), i, kind="photo") for i in range(1, 7)]
            picture = io.BytesIO()
            red.save(picture, format="PNG")
            sent.clear()
            with patch.object(bot.pipeline, "_read", return_value=fixture), \
                    patch.object(media, "prepare_image", return_value=picture.getvalue()):
                assert await bot.parse_x(BlockedEvent()) is True
            assert [x["type"] for x in sent] == ["text"] + ["image"] * 6
            print("OK: packaged local classifier, OCR and six image messages")
    finally:
        await bot.terminate()
    print("OK: metadata, config, handler, group allowlist, quoted link exclusion, "
          "QQ card, deduplication, OneBot text/video/PNG/GIF, blocked reply, False and shutdown")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("core", type=Path)
    cli.add_argument("package", type=Path)
    cli.add_argument("--routing-config", type=Path)
    cli.add_argument("--verify-screening", action="store_true",
                     help="Run the packaged ONNX and OCR models on a local fixture")
    args = cli.parse_args()
    core = args.core.resolve(strict=True)
    package = args.package.resolve(strict=True)
    routing = args.routing_config.resolve(strict=True) if args.routing_config else None
    old = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="astrbot-x-sdk-", ignore_cleanup_errors=True) as td:
        root = Path(td).resolve()
        os.environ["ASTRBOT_ROOT"] = td
        sys.path[:0] = [td, str(core)]
        sys.path.append(str(core / "data" / "site-packages"))
        os.chdir(root)
        try:
            asyncio.run(check(root, package, routing, args.verify_screening))
        finally:
            os.chdir(old)
