"""Run in vtla-train, bind localhost. Simulation never imports model dependencies."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from vtla.bridge import decode_observation
from vtla.model import QwenPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--modality", default="vtla", choices=["vtla", "vla", "tla"])
    a = p.parse_args()
    model = QwenPolicy(a.checkpoint, a.modality)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("Invalid sensor payload length")
                observation = decode_observation(json.loads(self.rfile.read(length)))
                output = {"prediction": model.generate(observation)}
                code = 200
            except Exception as exc:
                output = {"error": type(exc).__name__ + ": " + str(exc)}; code = 400
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(output).encode())
    print("Model ready on http://127.0.0.1:%d" % a.port, flush=True)
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
