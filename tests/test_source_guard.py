"""Synthetic public embed results, including metadata after the first four items."""
import unittest
from unittest.mock import patch

from tools.plugin_src import embed
from tools.plugin_src.models import ContentBlocked
from tests.test_live_regressions import DATA, PROOF


class EmbedGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_read_propagates_block_before_oembed_request(self):
        for changed in ({"possibly_sensitive": True}, {"text": "18+"},
                        {"note_tweet": {"text": "18+"}}, {"full_text": "18+"},
                        {"user": {**DATA["user"], "name": "18+"}},
                        {"photos": [{"url":"https://pbs.twimg.com/media/F.jpg", "alt_text":"18+"}]}):
            with self.subTest(changed=changed), patch.object(embed, "public_session") as http, \
                    patch.object(embed, "public_details", return_value={**DATA, **changed}):
                with self.assertRaises(ContentBlocked):
                    await embed.read_public("1234", 0)
                http.return_value.__aenter__.return_value.get.assert_not_called()

    def test_all_attachments_are_collected_and_checked(self):
        media = []
        for n in range(1, 7):
            media.append({"type":"photo", "media_url_https":f"https://pbs.twimg.com/media/P_{n}.jpg"})
            media.append({"type":"animated_gif", "video_info":{"variants":[{
                "content_type":"video/mp4", "url":f"https://video.twimg.com/tweet_video/G_{n}.mp4"
            }]}})
        data = {**DATA, "text":"", "mediaDetails":media, "quoted_tweet":{"possibly_sensitive":True}}
        post = embed._public_post("1234", data, PROOF)
        self.assertEqual([(m.index, m.kind) for m in post.media],
                         [(n, kind) for n in range(1, 7) for kind in ("photo", "animated_gif")])
        for field in ("alt_text", "ext_alt_text", "altText"):
            with self.subTest(field=field):
                media[-1][field] = "18+"
                with self.assertRaises(ContentBlocked):
                    embed._public_post("1234", data, PROOF)
                del media[-1][field]
        media[-1]["possibly_sensitive"] = True
        with self.assertRaises(ContentBlocked):
            embed._public_post("1234", data, PROOF)
