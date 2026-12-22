import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_interface.utils import (
    GEMINI,
    OPENROUTER,
    PROVIDER_ITEMS,
    get_provider_items,
    image_media_type,
    setup_logging,
    tag_provider_items,
)

JPEG = b"\xff\xd8\xff\xe0" + bytes(16)
PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "


class TestImageMediaType(unittest.TestCase):
    def test_content_decides_and_the_extension_is_the_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, data, expected in (
                ("a.jpg", JPEG, "image/jpeg"),
                ("a.png", PNG, "image/png"),
                ("a.webp", WEBP, "image/webp"),
                ("a.gif", b"GIF89a" + bytes(16), "image/gif"),
                ("mislabelled.jpg", PNG, "image/png"),
                ("noextension", WEBP, "image/webp"),
                ("other.jpg", b"unknown", "image/jpeg"),
                ("other.png", b"unknown", "image/png"),
                ("other", b"", "image/jpeg"),
            ):
                with self.subTest(name=name):
                    path = Path(directory) / name
                    path.write_bytes(data)
                    self.assertEqual(image_media_type(str(path)), expected)


class TestProviderItems(unittest.TestCase):
    def test_only_the_own_tag_is_returned(self):
        items = [{"type": "part"}]
        message = {
            "role": "assistant",
            PROVIDER_ITEMS: tag_provider_items(GEMINI, items),
        }
        self.assertEqual(get_provider_items(message, GEMINI), items)
        self.assertIsNone(get_provider_items(message, OPENROUTER))
        self.assertIsNone(get_provider_items({"role": "assistant"}, GEMINI))

    def test_untagged_state_is_ignored(self):
        for state in ([{"type": "reasoning"}], "text", {}, {"items": []}, None):
            with self.subTest(state=state):
                self.assertIsNone(get_provider_items({PROVIDER_ITEMS: state}, GEMINI))


class TestSetupLogging(unittest.TestCase):
    def test_directory_created_by_another_thread_meanwhile(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("llm_interface.utils.os.path.exists", return_value=False):
                setup_logging(logs_dir=directory, logger_name="test_setup_logging")


if __name__ == "__main__":
    unittest.main()
