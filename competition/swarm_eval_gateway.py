"""Serve one pinned Modal model to local or authenticated Docker evaluation clients."""

import argparse
import json
import logging
import os
import re
from contextlib import suppress
from hmac import compare_digest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
from urllib.error import HTTPError

_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_HOST = "127.0.0.1"
_PRIVATE_NETWORKS = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
logger = logging.getLogger(__name__)


def is_private_gateway_address(host):
    """Identify a loopback or RFC1918 IPv4 gateway address."""
    if host in {"localhost", "host.docker.internal"}:
        return True
    try:
        address = IPv4Address(host)
    except ValueError:
        return False
    return address.is_loopback or any(address in network for network in _PRIVATE_NETWORKS)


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
        return self.headers.get("Host", "").lower() in {f"{host}:{port}" for host in self.server.allowed_hosts}

    def _authorize(self):
        if not self._valid_host():
            self._error(HTTPStatus.FORBIDDEN, "Use the configured evaluation gateway host.")
            return False
        if self.server.token and not compare_digest(
            self.headers.get("Authorization", "").encode(), f"Bearer {self.server.token}".encode(),
        ):
            self._error(HTTPStatus.UNAUTHORIZED, "An evaluation gateway token is required.")
            return False
        return True

    def do_GET(self):
        if not self._authorize():
            return
        if self.path == "/v1/models":
            self._reply(HTTPStatus.OK, {
                "object": "list",
                "data": [{
                    "object": "model", "id": self.server.checkpoint,
                    "owned_by": "halo", "revision": self.server.revision,
                }],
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
        streaming = payload.get("stream", False)
        if type(streaming) is not bool or (streaming and self.server.generate_stream is None):
            raise ValueError("Use an authenticated streaming gateway for stream=true.")
        return payload

    def _stream(self, payload):
        frames = None
        started = False
        try:
            frames = self.server.generate_stream(payload)
            for frame in frames:
                if frame == "[DONE]":
                    if started:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    break
                if not isinstance(frame, dict) or frame.get("model") != self.server.checkpoint:
                    break
                if not started:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    started = True
                self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            pass
        finally:
            if frames is not None:
                with suppress(Exception):
                    frames.close()
        if started:
            with suppress(OSError):
                self.wfile.write(b'data: {"error":{"message":"The replica stream ended unexpectedly."}}\n\n')
                self.wfile.flush()
        else:
            self._error(HTTPStatus.BAD_GATEWAY, "The replica did not produce a valid completion stream.")

    def do_POST(self):
        if not self._authorize():
            return
        if self.path != "/v1/chat/completions":
            self._error(HTTPStatus.NOT_FOUND, "Unsupported endpoint.")
            return
        try:
            payload = self._read_payload()
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        if payload.get("stream"):
            self._stream(payload)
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


def build_gateway(port, checkpoint, revision, engine, *, bind=_HOST, allowed_host=None, token=None):
    """Verify the replica and bind to loopback or one authenticated private IPv4 interface."""
    address = IPv4Address(bind)
    if not is_private_gateway_address(bind):
        raise ValueError("Bind to loopback or a specific private Docker-accessible address.")
    if not address.is_loopback and (not allowed_host or not token):
        raise ValueError("A private interface requires an authenticated token and an explicit allowed host.")
    if token and not re.fullmatch(r"[A-Za-z0-9_-]{32,}", token):
        raise ValueError("Use a scoped gateway token of at least 32 URL-safe characters.")
    if allowed_host and (not token or not re.fullmatch(r"[A-Za-z0-9.-]+", allowed_host)):
        raise ValueError("An additional gateway hostname requires authentication and a valid hostname.")
    actual = engine.revision.remote()
    if actual != revision:
        raise ValueError(f"Modal engine revision {actual!r} does not match the expected revision {revision!r}")
    stream = engine.generate_stream.remote_gen if token else None
    server = ThreadingHTTPServer((bind, port), _GatewayHandler)
    server.checkpoint = checkpoint
    server.revision = actual
    server.token = token
    server.allowed_hosts = {bind, "localhost", allowed_host.lower()} if allowed_host else {bind, "localhost"}
    server.generate = engine.generate.remote
    server.generate_stream = stream
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Model ID served by the Modal app")
    parser.add_argument("--revision", required=True, help="Expected pinned revision reported by the replica")
    parser.add_argument("--replica", default=0, type=int, choices=(0, 1))
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--bind", default=_HOST, help="Specific loopback or private Docker-accessible IPv4 address")
    parser.add_argument("--allowed-host", help="Additional authenticated client hostname, e.g. host.docker.internal")
    parser.add_argument("--rollout-gpu", choices=("H100", "H200", "B200"), help="Use a compact private replica")
    args = parser.parse_args()
    import modal  # noqa: PLC0415 - the local HTTP bridge and its unit tests do not require the Modal SDK

    engine_class = modal.Cls.from_name("halo-swarm-vllm", "SwarmEngine")
    if args.rollout_gpu:
        engine_class = engine_class.with_options(gpu=args.rollout_gpu, max_containers=1, scaledown_window=60)
    engine = engine_class(checkpoint=args.checkpoint, replica=args.replica, compact=bool(args.rollout_gpu))
    logging.basicConfig(level=logging.INFO)
    with build_gateway(
        args.port, args.checkpoint, args.revision, engine, bind=args.bind, allowed_host=args.allowed_host,
        token=os.environ.get("SWARM_EVAL_GATEWAY_TOKEN"),
    ) as server:
        logger.info("Serving %s at http://%s:%d/v1", args.checkpoint, args.bind, server.server_port)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
