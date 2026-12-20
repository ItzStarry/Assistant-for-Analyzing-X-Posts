"""AstrBot 4.29 plugin entry point."""
import asyncio
from contextlib import suppress

import astrbot.api.message_components as Comp
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, StarTools

from .links import extract_ids
from .pipeline import Pipeline, allowed


def _parts(event):
    for piece in event.get_messages():
        if isinstance(piece, Comp.Plain):
            yield piece.text
        elif isinstance(piece, Comp.Json):
            yield piece.data
        elif isinstance(piece, Comp.Share):
            yield {"url": piece.url}


class XPostFilter(filter.CustomFilter):
    # AstrBot creates the filter when importing this module, before the plugin
    # instance exists. Its cfg argument is the conversation config, not ours.
    settings = None

    def filter(self, event, cfg):
        try:
            return (self.settings is not None and allowed(event, self.settings)
                    and bool(extract_ids(_parts(event))))
        except (TypeError, ValueError, AttributeError):
            # A malformed share should not stop other handlers or wake the bot.
            return False


class XParser(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config if config is not None else {}
        root = StarTools.get_data_dir("astrbot_plugin_x_parser")
        self.pipeline = Pipeline(context, self.config, root, Comp.Video, self.logger,
                                 image_type=Comp.Image.fromBytes)
        self._sweeper = None

    async def initialize(self):
        XPostFilter.settings = self.config
        if self._sweeper is None:
            self._sweeper = asyncio.create_task(self._sweep(), name="x-parser-cache")

    async def _sweep(self):
        while True:
            try:
                await asyncio.to_thread(self.pipeline.store.cleanup)
            except OSError as exc:
                self.logger.warning("X 缓存清理失败 (%s)", type(exc).__name__)
            await asyncio.sleep(600)

    async def terminate(self):
        if XPostFilter.settings is self.config:
            XPostFilter.settings = None
        if self._sweeper is not None:
            self._sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await self._sweeper
            self._sweeper = None

    @filter.custom_filter(XPostFilter)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def parse_x(self, event: AstrMessageEvent):
        """识别当前消息中的 X 主帖链接，仅回复已配置的 QQ 群。"""
        return await self.pipeline.handle(event, _parts(event))
