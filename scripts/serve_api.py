"""Optional local JSON API for a teammate using an independent web frontend."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict import load_model, predict

MAX_BODY_BYTES = 32768


def make_handler(model, allow_origin=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Do not persist query strings, request bodies, or user data.
            pass

        def _headers(self, status):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Origin")
            if allow_origin and self.headers.get("Origin") == allow_origin:
                self.send_header("Access-Control-Allow-Origin", allow_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _json(self, status, payload):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._headers(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self._headers(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok", "model_name": model["model_name"]})
            else:
                self._json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/predict":
                self._json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    self._json(413, {"error": "请求为空或过长。"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("请求必须是包含 text 字段的 JSON 对象。")
                self._json(200, predict(body.get("text"), model))
            except (ValueError, UnicodeError) as exc:
                # JSONDecodeError includes location only, not message content; avoid raw user text anyway.
                message = "JSON 格式不正确。" if isinstance(exc, json.JSONDecodeError) else str(exc)
                self._json(400, {"error": message})
            except Exception:
                self._json(500, {"error": "模型推理失败，请检查本地模型配置。"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-origin", default=None,
                        help="Exact local development origin, e.g. http://localhost:5173")
    args = parser.parse_args()
    model = load_model()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model, args.allow_origin))
    print(f"Ready at http://127.0.0.1:{args.port}; local development only.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
