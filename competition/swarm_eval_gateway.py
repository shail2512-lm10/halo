"""Serve localhost-only GET /v1/models and non-streaming POST /v1/chat/completions for trusted evaluation clients.

The gateway forwards model requests to one pinned Modal replica. It neither runs tools nor accepts network clients.
"""

import argparse
import json
import logging
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_HOST = "127.0.0.1"
logger = logging.getLogger(__name__)


class _GatewayHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, format, *args):
        # Clients may include private information in URLs or headers.
        pass

    def _reply(self, status, body):
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._reply(status, {"error": {"message": message, "type": kind, "code": int(status)}})

    def _valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"{_HOST}:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self._valid_host():
            self._error(HTTPStatus.FORBIDDEN, "Connect directly to the localhost gateway.")
        elif self.path == "/v1/models":
            self._reply(HTTPStatus.OK, {
                "object": "list",
                "data": [{"object": "model", "id": self.server.checkpoint, "owned_by": "halo"}],
            })
        else:
            self._error(HTTPStatus.NOT_FOUND, "Unsupported endpoint.")

    def _read_payload(self):
        if self.headers.get("Transfer-Encoding") or self.headers.get_content_type() != "application/json":
            raise ValueError("Send a JSON request with Content-Length.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length.") from exc
        if not 0 < length <= _MAX_REQUEST_BYTES:
            raise ValueError("Invalid request body size.")
        try:
            payload = json.loads(self.rfile.read(length))
        except (ValueError, TimeoutError) as exc:
            raise ValueError("Invalid JSON request body.") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ValueError("Send a JSON object with a messages list.")
        if payload.get("model") != self.server.checkpoint:
            raise ValueError("Request a model listed by /v1/models.")
        if payload.get("stream", False) is not False:
            raise ValueError("The gateway supports non-streaming chat completions only.")
        return payload

    def do_POST(self):
        if not self._valid_host():
            self._error(HTTPStatus.FORBIDDEN, "Connect directly to the localhost gateway.")
            return
        if self.path != "/v1/chat/completions":
            self._error(HTTPStatus.NOT_FOUND, "Unsupported endpoint.")
            return
        try:
            payload = self._read_payload()
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        try:
            reply = self.server.generate(payload)
        except HTTPError as exc:
            status = exc.code if 400 <= exc.code <= 599 else HTTPStatus.BAD_GATEWAY
            self._error(status, "The vLLM replica rejected the request.")
            return
        except Exception:
            self._error(HTTPStatus.BAD_GATEWAY, "The Modal replica failed to return a completion.")
            return
        if not isinstance(reply, dict) or reply.get("model") != self.server.checkpoint:
            self._error(HTTPStatus.BAD_GATEWAY, "The replica returned an unexpected model.")
            return
        self._reply(HTTPStatus.OK, reply)


def build_gateway(port, checkpoint, revision, engine):
    """Verify the replica identity and bind the HTTP gateway to localhost."""
    actual = engine.revision.remote()
    if actual != revision:
        raise ValueError(f"Modal engine revision {actual!r} does not match the expected revision {revision!r}")
    server = ThreadingHTTPServer((_HOST, port), _GatewayHandler)
    server.checkpoint = checkpoint
    server.generate = engine.generate.remote
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Model ID served by the Modal app")
    parser.add_argument("--revision", required=True, help="Expected pinned revision reported by the replica")
    parser.add_argument("--replica", default=0, type=int, choices=(0, 1))
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    import modal  # noqa: PLC0415 - the local HTTP bridge and its unit tests do not require the Modal SDK

    engine_class = modal.Cls.from_name("halo-swarm-vllm", "SwarmEngine")
    engine = engine_class(checkpoint=args.checkpoint, replica=args.replica)
    logging.basicConfig(level=logging.INFO)
    with build_gateway(args.port, args.checkpoint, args.revision, engine) as server:
        logger.info("Serving %s at http://%s:%d/v1", args.checkpoint, _HOST, server.server_port)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
