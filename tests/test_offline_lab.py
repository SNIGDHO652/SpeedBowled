from unittest import TestCase

from app import app


class OfflineLabTests(TestCase):
    def test_entry_and_nested_assets(self):
        client = app.test_client()
        with client.get("/") as root:
            self.assertIn(b"/offline/lab/#improve", root.data)
        with client.get("/offline/lab/") as page:
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Improve your app", page.data)
        for path in ("sw.js", "lab/learning.js", "lab/starter.onnx", "lab/worker.js"):
            with self.subTest(path=path), client.get("/offline/" + path) as asset:
                self.assertEqual(asset.status_code, 200)
                self.assertGreater(len(asset.data), 100)
