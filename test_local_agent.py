import json
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from app.local_agent import local_model, run, save

docs = [dict(text="来週の会議は木曜日です。", source="memo#1")]
valid = json.dumps(dict(answer="木曜日", evidence=[dict(id=1, quote="会議は木曜日です。")]))

class Tests(unittest.TestCase):
    def test_retry(self):
        replies = iter(['{"search":"会議"}', 'invalid', valid])
        result = run("予定", docs, lambda _: next(replies))
        self.assertEqual(result["calls"], 3)
        self.assertEqual(result["searches"][1]["hits"], 1)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(json.loads(save(folder, result).read_text(encoding="utf8")), result)

    def test_fake_quote(self):
        with self.assertRaises(ValueError):
            run("会議", docs, lambda _: valid.replace('u6728', 'u6c34'))

    def test_bound(self):
        calls = []
        with self.assertRaises(ValueError):
            run("会議", docs, lambda _: calls.append(1) or '{"search":"別"}')
        self.assertEqual(len(calls), 4)

    def test_remote(self):
        for url in ["https://example.com/v1", "http://localhost@other/v1"]:
            with self.assertRaises(ValueError):
                local_model(url, "x")

    def test_http(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices":[{"message":{"content":valid}}]}).encode())
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            Thread(target=server.handle_request, daemon=True).start()
            ask = local_model(f"http://localhost:{server.server_port}/v1", "mock")
            self.assertEqual(run("会議", docs, ask)["answer"], "木曜日")
