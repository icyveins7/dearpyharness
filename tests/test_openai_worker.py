"""Integration tests for the direct OpenAI-compatible worker."""

from __future__ import annotations

import json
import queue
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dearpyharness.app import _OpenAIClientWorker


class _RecordedRequest:
    """Captured HTTP request details for assertions."""

    def __init__(self, authorization: str | None, body: dict[str, Any]) -> None:
        """Store authorization header and parsed JSON body.

        Parameters
        ----------
        authorization : str | None
            HTTP Authorization header value.
        body : dict[str, Any]
            Decoded JSON payload sent by the OpenAI client.
        """
        self.authorization = authorization
        self.body = body


class _FakeOpenAIServer:
    """Minimal local HTTP server emulating OpenAI streaming chat completions."""

    def __init__(self) -> None:
        """Start a local HTTP server on an ephemeral loopback port."""
        self.requests: list[_RecordedRequest] = []
        self.fail_next = False
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            """Serve streaming SSE chat completion responses."""

            def do_POST(self) -> None:
                """Handle ``POST /v1/chat/completions`` requests."""
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(
                    _RecordedRequest(self.headers.get("Authorization"), payload)
                )

                if parent.fail_next:
                    parent.fail_next = False
                    error_body = json.dumps(
                        {"error": {"message": "bad request", "type": "invalid_request_error"}}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(error_body)))
                    self.end_headers()
                    self.wfile.write(error_body)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                last_user = payload["messages"][-1]["content"]
                chunks = [
                    {"choices": [{"index": 0, "delta": {"content": "Echo: "}}]},
                    {"choices": [{"index": 0, "delta": {"content": last_user}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, format: str, *args: Any) -> None:
                """Silence standard HTTP server stderr logs during tests."""

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the local HTTP server."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _drain_until(
    events: queue.Queue[tuple[str, Any]],
    stop_event: str,
    timeout: float = 10.0,
) -> list[tuple[str, Any]]:
    """Collect worker events until ``stop_event`` is observed.

    Parameters
    ----------
    events : queue.Queue[tuple[str, Any]]
        Worker event queue.
    stop_event : str
        Event name that terminates collection.
    timeout : float, optional
        Maximum seconds to wait per event.

    Returns
    -------
    list[tuple[str, Any]]
        Collected ``(event, payload)`` pairs including ``stop_event``.
    """
    collected: list[tuple[str, Any]] = []
    while True:
        item = events.get(timeout=timeout)
        collected.append(item)
        if item[0] == stop_event:
            return collected


class OpenAIClientWorkerTests(unittest.TestCase):
    """Exercise streaming chat and lifecycle for ``_OpenAIClientWorker``."""

    def test_connect_stream_history_and_error_recovery(self) -> None:
        """Stream multi-turn completions, preserve history on errors, and disconnect."""
        server = _FakeOpenAIServer()
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        worker = _OpenAIClientWorker(events)
        try:
            worker.connect(server.base_url, "secret-key", "test-model")
            connected = _drain_until(events, "connected")
            self.assertEqual(connected, [("connected", "OpenAI (test-model)")])

            worker.send_prompt("hello")
            turn_one = _drain_until(events, "turn_finished")
            self.assertEqual(
                [payload for kind, payload in turn_one if kind == "agent_chunk"],
                ["Echo: ", "hello"],
            )

            server.fail_next = True
            worker.send_prompt("broken")
            failed_turn = _drain_until(events, "turn_finished")
            self.assertTrue(any(kind == "error" for kind, _ in failed_turn))

            worker.send_prompt("again")
            turn_two = _drain_until(events, "turn_finished")
            self.assertEqual(
                [payload for kind, payload in turn_two if kind == "agent_chunk"],
                ["Echo: ", "again"],
            )

            self.assertEqual(len(server.requests), 3)
            self.assertEqual(server.requests[0].authorization, "Bearer secret-key")
            self.assertEqual(server.requests[0].body["model"], "test-model")
            self.assertEqual(
                server.requests[2].body["messages"],
                [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "Echo: hello"},
                    {"role": "user", "content": "again"},
                ],
            )

            worker.disconnect()
            disconnected = _drain_until(events, "disconnected")
            self.assertEqual(disconnected, [("disconnected", "")])
        finally:
            worker.close()
            server.close()

    def test_blank_token_uses_placeholder_api_key(self) -> None:
        """Allow empty API keys for local OpenAI-compatible servers."""
        server = _FakeOpenAIServer()
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        worker = _OpenAIClientWorker(events)
        try:
            worker.connect(server.base_url, "", "local-model")
            _drain_until(events, "connected")
            worker.send_prompt("ping")
            _drain_until(events, "turn_finished")
            self.assertEqual(server.requests[0].authorization, "Bearer no-key")
            worker.disconnect()
            _drain_until(events, "disconnected")
        finally:
            worker.close()
            server.close()


if __name__ == "__main__":
    unittest.main()
